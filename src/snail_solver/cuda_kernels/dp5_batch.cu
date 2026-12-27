// Fused per-trajectory DP5(4) for the SNAIL Rabi table: one thread block per trajectory.
// Same math as snail_solver.gpu_rabi._build_solver (JAX): H(t) = sum_n g_n X(t)^n + D by
// Horner, X v = sum_l coef_l(t) val_l v[col_l] (every letter has <= 1 nonzero per row),
// Dormand-Prince 5(4) with the Rust/JAX controller (Hairer RMS norm, PI beta 0.04, landing
// rules), eta_p(t) from the same piecewise 8-point barycentric tables. Differences from the
// JAX/CPU engines are floating-point summation order only.
//
// Built on first use by snail_solver.cuda_dp5 (nvcc -O3 -arch=sm_XY -shared).
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

struct cplx { double re, im; };
__device__ __forceinline__ cplx cmk(double r, double i) { cplx c; c.re = r; c.im = i; return c; }
__device__ __forceinline__ cplx cadd(cplx a, cplx b) { return cmk(a.re + b.re, a.im + b.im); }
__device__ __forceinline__ cplx cmul(cplx a, cplx b) {
    return cmk(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
__device__ __forceinline__ cplx cscale(double s, cplx a) { return cmk(s * a.re, s * a.im); }

#define MAXLET 32
#define MAXG 8
#define NV 10            // global scratch per trajectory: y, k1..k7, tmp, yi (tmp/yi used when lean)

struct Static {
    int dim, nlet, nmax;
    const int* colmap;      // (nlet, dim)
    const cplx* valmap;     // (nlet, dim)
    const double* lamp;     // (nlet)
    const int* tone;        // (nlet), -1 = no pump factor
    const int* conjf;       // (nlet)
    const double* g;        // (nmax+1)
    const cplx* diag;       // (dim)
};

struct Batch {
    int nseg, wmax, n_stop;
    const double* freq;     // (B, nlet)
    const double* t0s;      // (B, nseg)
    const double* hs;       // (B, nseg)
    const int* ns;          // (B, nseg)
    const cplx* tab;        // (B, nseg, wmax)
    const cplx* y0;         // (B, dim)
    const double* stops;    // (B, n_stop)
    const int* nstop;       // (B)
    cplx* ys;               // (B, n_stop, dim) output
    long long* nacc; long long* nrej; int* failed;
    cplx* scratch;          // (B, NV, dim)
    double rtol, atol;
    int lean;               // 1: only acc in shared memory (large dim: more blocks per SM)
};

__device__ cplx eta_at(const Batch& bt, int b, double t) {
    const double* t0s = bt.t0s + (long long)b * bt.nseg;
    const double* hs = bt.hs + (long long)b * bt.nseg;
    const int* ns = bt.ns + (long long)b * bt.nseg;
    // searchsorted(t0s, t, side="right") - 1, clipped to [0, nseg-1]
    int cnt = 0;
    for (int q = 0; q < bt.nseg; ++q) if (t0s[q] <= t) cnt++;
    int k = cnt - 1; if (k < 0) k = 0; if (k > bt.nseg - 1) k = bt.nseg - 1;
    double sk = (t - t0s[k]) / hs[k];
    int i0 = (int)floor(sk) - 3;
    if (i0 > ns[k] - 8) i0 = ns[k] - 8;
    if (i0 < 0) i0 = 0;
    const cplx* v = bt.tab + ((long long)b * bt.nseg + k) * bt.wmax + i0;
    const double w8[8] = {1, -7, 21, -35, 35, -21, 7, -1};
    double c[8]; bool anyhit = false; cplx hitv = cmk(0, 0);
    for (int j = 0; j < 8; ++j) {
        double d = sk - (double)(i0 + j);
        if (d == 0.0) { anyhit = true; hitv = cadd(hitv, v[j]); c[j] = w8[j]; }
        else c[j] = w8[j] / d;
    }
    if (anyhit) return hitv;
    cplx num = cmk(0, 0); double den = 0.0;
    for (int j = 0; j < 8; ++j) { num = cadd(num, cscale(c[j], v[j])); den += c[j]; }
    return cmk(num.re / den, num.im / den);
}

// block-wide sum of one double per thread (red has blockDim doubles)
__device__ double block_sum(double x, double* red) {
    int tid = threadIdx.x;
    red[tid] = x; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    double r = red[0]; __syncthreads();
    return r;
}

// out = -i (sum_n g_n X^n y + D y) at time t
__device__ void rhs(const Static& S, const Batch& bt, int b, double t, const cplx* y,
                    cplx* out, cplx* acc, cplx* tmp, cplx* coef) {
    int tid = threadIdx.x, dim = S.dim;
    if (tid == 0) coef[MAXLET] = eta_at(bt, b, t);
    __syncthreads();
    if (tid < S.nlet) {
        cplx e = coef[MAXLET];
        cplx pump = S.tone[tid] < 0 ? cmk(1.0, 0.0) : (S.conjf[tid] ? cmk(e.re, -e.im) : e);
        double ph = -bt.freq[(long long)b * S.nlet + tid] * t;
        double la = S.lamp[tid];
        coef[tid] = cmul(cmk(la * cos(ph), la * sin(ph)), pump);
    }
    __syncthreads();
    for (int i = tid; i < dim; i += blockDim.x) acc[i] = cscale(S.g[S.nmax], y[i]);
    __syncthreads();
    for (int n = S.nmax - 1; n >= 0; --n) {
        for (int i = tid; i < dim; i += blockDim.x) {
            cplx s = cmk(0, 0);
            for (int l = 0; l < S.nlet; ++l) {
                long long o = (long long)l * dim + i;
                double v = S.valmap[o].re;           // ladder entries are real (sqrt n, 1, 0)
                cplx c = coef[l];
                s = cadd(s, cmul(cmk(c.re * v, c.im * v), acc[S.colmap[o]]));
            }
            tmp[i] = cadd(s, cscale(S.g[n], y[i]));
        }
        __syncthreads();
        for (int i = tid; i < dim; i += blockDim.x) acc[i] = tmp[i];
        __syncthreads();
    }
    for (int i = tid; i < dim; i += blockDim.x) {
        cplx a = cadd(acc[i], cmul(S.diag[i], y[i]));
        out[i] = cmk(a.im, -a.re);                       // -i * a
    }
    __syncthreads();
}

__constant__ double cA[5][5] = {
    {1.0 / 5, 0, 0, 0, 0},
    {3.0 / 40, 9.0 / 40, 0, 0, 0},
    {44.0 / 45, -56.0 / 15, 32.0 / 9, 0, 0},
    {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729, 0},
    {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656}};
__constant__ double cC[5] = {1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1.0};
__constant__ double cB[6] = {35.0 / 384, 0.0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84};
__constant__ double cE[7] = {71.0 / 57600, 0.0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200,
                             22.0 / 525, -1.0 / 40};

#define MAX_ITERS 50000000LL

__global__ void dp5_kernel(Static S, Batch bt) {
    extern __shared__ double smem[];                   // [acc, tmp, yi] (3 dim cplx) + blockDim doubles
    __shared__ cplx coef[MAXLET + 1];
    int b = blockIdx.x, tid = threadIdx.x, dim = S.dim;
    cplx* base = bt.scratch + (long long)b * NV * dim;
    cplx* y = base; cplx* ks[7]; for (int j = 0; j < 7; ++j) ks[j] = base + (1 + j) * dim;
    cplx* acc = (cplx*)smem; cplx* tmp; cplx* yi; double* red;
    if (bt.lean) { tmp = base + 8 * dim; yi = base + 9 * dim; red = (double*)(acc + dim); }
    else { tmp = acc + dim; yi = tmp + dim; red = (double*)(yi + dim); }
    const double rtol = bt.rtol, atol = bt.atol;
    const double* stops = bt.stops + (long long)b * bt.n_stop;
    int nst = bt.nstop[b];

    for (int i = tid; i < dim; i += blockDim.x) y[i] = bt.y0[(long long)b * dim + i];
    __syncthreads();
    rhs(S, bt, b, 0.0, y, ks[0], acc, tmp, coef);
    // initial step (Hairer heuristic, as JAX)
    double p0 = 0, p1 = 0;
    for (int i = tid; i < dim; i += blockDim.x) {
        double sr = atol + rtol * fabs(y[i].re), si = atol + rtol * fabs(y[i].im);
        p0 += (y[i].re / sr) * (y[i].re / sr) + (y[i].im / si) * (y[i].im / si);
        p1 += (ks[0][i].re / sr) * (ks[0][i].re / sr) + (ks[0][i].im / si) * (ks[0][i].im / si);
    }
    double d0 = block_sum(p0, red), d1 = block_sum(p1, red);
    double t_end = stops[nst - 1];
    double h = (d0 < 1e-10 || d1 < 1e-10) ? 1e-6 : 0.01 * sqrt(d0 / d1);
    h = fmin(h, t_end);
    double t = 0.0, fo = 1e-4; bool lastrej = false, failed = false;
    long long nacc = 0, nrej = 0;

    for (int s = 0; s < bt.n_stop; ++s) {
        double target = stops[s];
        while (t < target && !failed) {
            double h_free = h;
            bool clipped = t + h >= target;
            if (clipped) h = target - t;
            for (int st = 0; st < 5; ++st) {
                for (int i = tid; i < dim; i += blockDim.x) {
                    cplx sum = cmk(0, 0);
                    for (int j = 0; j <= st; ++j)
                        if (cA[st][j] != 0.0) sum = cadd(sum, cscale(cA[st][j], ks[j][i]));
                    yi[i] = cadd(y[i], cscale(h, sum));
                }
                __syncthreads();
                rhs(S, bt, b, t + cC[st] * h, yi, ks[st + 1], acc, tmp, coef);
            }
            // yn into yi
            for (int i = tid; i < dim; i += blockDim.x) {
                cplx sum = cmk(0, 0);
                for (int j = 0; j < 6; ++j) if (cB[j] != 0.0) sum = cadd(sum, cscale(cB[j], ks[j][i]));
                yi[i] = cadd(y[i], cscale(h, sum));
            }
            __syncthreads();
            double t7 = clipped ? target : t + h;
            rhs(S, bt, b, t7, yi, ks[6], acc, tmp, coef);
            double pe = 0;
            for (int i = tid; i < dim; i += blockDim.x) {
                cplx sum = cmk(0, 0);
                for (int j = 0; j < 7; ++j) if (cE[j] != 0.0) sum = cadd(sum, cscale(cE[j], ks[j][i]));
                double er = h * sum.re, ei = h * sum.im;
                double sr = atol + rtol * fmax(fabs(y[i].re), fabs(yi[i].re));
                double si = atol + rtol * fmax(fabs(y[i].im), fabs(yi[i].im));
                pe += (er / sr) * (er / sr) + (ei / si) * (ei / si);
            }
            double err = sqrt(block_sum(pe, red) / (2.0 * dim));
            double fac11 = pow(err, 0.2 - 0.04 * 0.75);
            double fac = fmin(fmax((fac11 / pow(fo, 0.04)) / 0.9, 1.0 / 10.0), 1.0 / 0.2);
            double hnew = h / fac;
            bool accp = err <= 1.0;
            double h_acc = lastrej ? fmin(hnew, h) : hnew;
            if (clipped) h_acc = fmax(hnew, h_free);
            double h_rej = h / fmin(1.0 / 0.2, fac11 / 0.9);
            bool bad = !isfinite(err) || (nacc + nrej >= MAX_ITERS);
            if (accp) {
                t = clipped ? target : t + h;
                h = h_acc;
                for (int i = tid; i < dim; i += blockDim.x) { y[i] = yi[i]; ks[0][i] = ks[6][i]; }
                fo = fmax(err, 1e-4); lastrej = false; nacc++;
            } else {
                h = h_rej; lastrej = true; nrej++;
            }
            failed = failed || bad;
            __syncthreads();
        }
        cplx* out = bt.ys + ((long long)b * bt.n_stop + s) * dim;
        for (int i = tid; i < dim; i += blockDim.x) out[i] = y[i];
    }
    if (tid == 0) { bt.nacc[b] = nacc; bt.nrej[b] = nrej; bt.failed[b] = failed ? 1 : 0; }
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

template <typename T> static int up(T** d, const T* h, size_t n) {
    CK(cudaMalloc((void**)d, n * sizeof(T) + 8));
    if (h) CK(cudaMemcpy(*d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

// Host entry. Complex arrays are interleaved doubles. Returns 0 on success; kernel_ms set.
extern "C" int dp5_device_count() { int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess) return 0; return n; }

extern "C" int dp5_run(int device, int B, int dim, int nlet, int nmax,
                       const int* colmap, const double* valmap, const double* lamp,
                       const int* tone, const int* conjf, const double* g, const double* diag,
                       int nseg, int wmax, int n_stop,
                       const double* freq, const double* t0s, const double* hs, const int* ns,
                       const double* tab, const double* y0, const double* stops, const int* nstop,
                       double rtol, double atol, int threads,
                       double* ys, long long* nacc, long long* nrej, int* failed,
                       double* kernel_ms) {
    CK(cudaSetDevice(device));
    if (nlet > MAXLET || nmax + 1 > MAXG) { fprintf(stderr, "dp5: nlet/nmax too large\n"); return -2; }
    Static S; Batch bt;
    int *d_col, *d_tone, *d_conj, *d_ns, *d_nstop, *d_failed;
    double *d_lamp, *d_g, *d_freq, *d_t0s, *d_hs, *d_stops;
    cplx *d_val, *d_diag, *d_tab, *d_y0, *d_ys, *d_scr;
    long long *d_nacc, *d_nrej;
    size_t ND = (size_t)nlet * dim;
    if (up(&d_col, colmap, ND) || up(&d_val, (const cplx*)valmap, ND) || up(&d_lamp, lamp, nlet) ||
        up(&d_tone, tone, nlet) || up(&d_conj, conjf, nlet) || up(&d_g, g, nmax + 1) ||
        up(&d_diag, (const cplx*)diag, dim) ||
        up(&d_freq, freq, (size_t)B * nlet) || up(&d_t0s, t0s, (size_t)B * nseg) ||
        up(&d_hs, hs, (size_t)B * nseg) || up(&d_ns, ns, (size_t)B * nseg) ||
        up(&d_tab, (const cplx*)tab, (size_t)B * nseg * wmax) || up(&d_y0, (const cplx*)y0, (size_t)B * dim) ||
        up(&d_stops, stops, (size_t)B * n_stop) || up(&d_nstop, nstop, (size_t)B) ||
        up(&d_ys, (const cplx*)nullptr, (size_t)B * n_stop * dim) ||
        up(&d_scr, (const cplx*)nullptr, (size_t)B * NV * dim) ||
        up(&d_nacc, (const long long*)nullptr, (size_t)B) || up(&d_nrej, (const long long*)nullptr, (size_t)B) ||
        up(&d_failed, (const int*)nullptr, (size_t)B)) return -1;
    S.dim = dim; S.nlet = nlet; S.nmax = nmax; S.colmap = d_col; S.valmap = d_val; S.lamp = d_lamp;
    S.tone = d_tone; S.conjf = d_conj; S.g = d_g; S.diag = d_diag;
    bt.nseg = nseg; bt.wmax = wmax; bt.n_stop = n_stop; bt.freq = d_freq; bt.t0s = d_t0s; bt.hs = d_hs;
    bt.ns = d_ns; bt.tab = d_tab; bt.y0 = d_y0; bt.stops = d_stops; bt.nstop = d_nstop; bt.ys = d_ys;
    bt.nacc = d_nacc; bt.nrej = d_nrej; bt.failed = d_failed; bt.scratch = d_scr;
    bt.rtol = rtol; bt.atol = atol;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    // lean layout when three dim-vectors would leave room for < 3 blocks per SM
    bt.lean = (3 * (size_t)dim * sizeof(cplx) > 72 * 1024) ? 1 : 0;
    size_t shbytes = (bt.lean ? 1 : 3) * (size_t)dim * sizeof(cplx) + threads * sizeof(double);
    CK(cudaFuncSetAttribute(dp5_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shbytes));
    dp5_kernel<<<B, threads, shbytes>>>(S, bt);
    cudaEventRecord(e1);
    CK(cudaGetLastError());
    CK(cudaEventSynchronize(e1));
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); *kernel_ms = ms;
    CK(cudaMemcpy(ys, d_ys, (size_t)B * n_stop * dim * sizeof(cplx), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nacc, d_nacc, B * sizeof(long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nrej, d_nrej, B * sizeof(long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(failed, d_failed, B * sizeof(int), cudaMemcpyDeviceToHost));
    void* fr[] = {d_col, d_val, d_lamp, d_tone, d_conj, d_g, d_diag, d_freq, d_t0s, d_hs, d_ns, d_tab,
                  d_y0, d_stops, d_nstop, d_ys, d_scr, d_nacc, d_nrej, d_failed};
    for (void* p : fr) cudaFree(p);
    return 0;
}
