"""Batched GPU solves for the Rabi (gate-shaped chevron) table.

`rabi_shift_table` needs ``amp_points * wp_points`` independent trajectories (1681 for
41 x 41). On the CPU each is one Rust DP5 solve in a process pool; here they run as ONE
vectorised JAX program per group, on every visible GPU.

The physics and the method are the Rust engine's (:mod:`snail_solver.rust_engine`):
  * H(t) = sum_n g_n X(t)^n + D on the exact union sparsity pattern of X(t) (no RWA, no
    Floquet, every counter-rotating term), applied by Horner;
  * per trajectory adaptive Dormand-Prince 5(4) with the Rust controller (Hairer RMS norm,
    PI beta = 0.04, initial-step heuristic, steps landing exactly on output times, FSAL
    restart after a landing, ``h = max(hnew, h_free)`` after a landing);
  * eta_p(t) from the SAME guard-verified piecewise tables the Rust engine uses
    (``rust_engine._eta_segments``: ``_eta_at`` sampled between envelope breakpoints,
    8-point barycentric Lagrange), and steps land on the same breakpoints.
Differences from the CPU result are floating-point only (GPU summation order, the
landing-step FSAL derivative evaluated at the landing time): ~1e-11 on the states.

Single pump tone (the Rabi stage); anything else is left to the CPU (``prefetch``
returns only what it solved).
Enabled with ``SNAIL_GPU_RABI=1`` together with ``SNAIL_ENGINE=rust``.
"""
from __future__ import annotations

import os
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GROUP = int(os.environ.get("SNAIL_GPU_GROUP", "4096"))    # max trajectories per GPU program
# groups per device: 1 on a single GPU (largest batch wins), 3 across several GPUs so the
# longest-first queue can balance them (measured on H200: 86 s vs 161 s for 5 groups on
# one GPU; 72.6 s for 3 per GPU over 7 GPUs)
_GPD = os.environ.get("SNAIL_GPU_GROUPS_PER_DEV", "")
UNROLL = int(os.environ.get("SNAIL_GPU_UNROLL", "1"))       # DP5 steps per loop iteration
MAX_ITERS = 50_000_000


def pool_context():
    """multiprocessing context for CPU pools while the GPU path is on: workers must not be
    forked from a process whose JAX/CUDA runtime is already running (fork + JAX threads
    can deadlock), so use forkserver (spawn on macOS); None = the platform default."""
    if not enabled():
        return None
    import multiprocessing as mp
    import sys
    return mp.get_context("spawn" if sys.platform == "darwin" else "forkserver")


def enabled() -> bool:
    return (os.environ.get("SNAIL_GPU_RABI", "") not in ("", "0")
            and os.environ.get("SNAIL_ENGINE", "").lower() == "rust")


# ---------------------------------------------------------------------------
# host side: couplers -> batch arrays
# ---------------------------------------------------------------------------
class _Static:
    """Trajectory-independent model: letters on the union pattern, g_n, diagonal."""

    def __init__(self, pk: Dict[str, Any]):
        self.pk = pk
        nlet = len(pk["l_freq"]); ptr = pk["l_ptr"]
        pairs = sorted(set(zip(pk["l_row"].tolist(), pk["l_col"].tolist())))
        slot = {p: i for i, p in enumerate(pairs)}
        self.rows = np.array([p[0] for p in pairs], np.int32)
        self.cols = np.array([p[1] for p in pairs], np.int32)
        L = np.zeros((nlet, len(pairs)), complex)
        for l in range(nlet):
            for k in range(ptr[l], ptr[l + 1]):
                L[l, slot[(int(pk["l_row"][k]), int(pk["l_col"][k]))]] += pk["l_val"][k]
        self.L = L
        self.dim = int(pk["dim"])

    def same(self, pk: Dict[str, Any]) -> bool:
        a = self.pk
        return all(np.array_equal(a[k], pk[k]) for k in
                   ("l_ptr", "l_row", "l_col", "l_val", "l_amp", "l_tone", "l_conj", "g", "diag")
                   ) and int(a["dim"]) == int(pk["dim"])


# ---------------------------------------------------------------------------
# device side
# ---------------------------------------------------------------------------
_COMPILED: Dict[Any, Any] = {}


def _build_solver(st: _Static, n_stop: int, n_out: int, rtol: float, atol: float):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax

    pk = st.pk
    dim = st.dim
    L = jnp.asarray(st.L); rows = jnp.asarray(st.rows); cols = jnp.asarray(st.cols)
    lamp = jnp.asarray(pk["l_amp"]); tone = jnp.asarray(pk["l_tone"]); conj = jnp.asarray(pk["l_conj"])
    g = [float(x) for x in pk["g"]]; nmax = len(g) - 1
    diag = jnp.asarray(pk["diag"])
    A = [[1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9],
         [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
         [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]]
    Cc = [1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0]
    B5 = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]
    E = [71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40]

    w8 = jnp.asarray([(-1.0) ** j * float(__import__("math").comb(7, j)) for j in range(8)])

    def eta(t, es):
        t0s, hs, ns, tab = es
        k = jnp.clip(jnp.searchsorted(t0s, t, side="right") - 1, 0, t0s.shape[0] - 1)
        sk = (t - t0s[k]) / hs[k]
        i0 = jnp.clip(jnp.floor(sk).astype(jnp.int32) - 3, 0, ns[k] - 8).astype(jnp.int32)
        v = lax.dynamic_slice(tab, (k.astype(jnp.int32), i0), (1, 8))[0]   # 8 values, no row copy
        d = sk - (i0 + jnp.arange(8))
        hit = d == 0.0
        c = w8 / jnp.where(hit, 1.0, d)
        interp = jnp.sum(c * v) / jnp.sum(c)
        return jnp.where(jnp.any(hit), jnp.sum(jnp.where(hit, v, 0.0)), interp)

    # Every letter operator (a, a^dagger, ... on one mode) has at most ONE nonzero per
    # row, so O_l v = val_l * v[col_l] and X v = sum_l coef_l val_l v[col_l]: a fused
    # gather + multiply-add (no scatter, no padded dense products, X never built).
    nlet = len(pk["l_freq"]); ptr = pk["l_ptr"]
    colmap = np.zeros((nlet, dim), np.int32); valmap = np.zeros((nlet, dim), complex)
    for l in range(nlet):
        r_ = pk["l_row"][ptr[l]:ptr[l + 1]]; c_ = pk["l_col"][ptr[l]:ptr[l + 1]]
        if len(np.unique(r_)) != len(r_):
            raise ValueError("gpu_rabi: a letter operator has >1 nonzero in a row")
        colmap[l, r_] = c_; valmap[l, r_] = pk["l_val"][ptr[l]:ptr[l + 1]]
    colmap = jnp.asarray(colmap); valmap = jnp.asarray(valmap)

    def rhs(t, y, freq, es):
        e = eta(t, es)
        pump = jnp.where(tone < 0, 1.0 + 0j, jnp.where(conj, jnp.conj(e), e))
        ph = -freq * t
        coef = (lamp * jnp.cos(ph) + 1j * (lamp * jnp.sin(ph))) * pump
        cv = coef[:, None] * valmap                      # (nlet, dim), once per RHS

        def Xv(v):
            return jnp.sum(cv * v[colmap], axis=0)
        acc = g[nmax] * y
        for n in range(nmax - 1, -1, -1):
            acc = Xv(acc) + g[n] * y
        return -1j * (acc + diag * y)

    def comp(z):
        return jnp.concatenate([z.real, z.imag])

    def solve_one(freq, es, y0, stops, rec, nstop):
        # Outer scan over landing times, inner adaptive while-loop up to each: the state at
        # every landing is the scan's output (written once per stop, not carried per step).
        t_end = stops[nstop - 1]
        k1 = rhs(0.0, y0, freq, es)
        sc = atol + rtol * jnp.abs(comp(y0))
        d0 = jnp.sum((comp(y0) / sc) ** 2); d1 = jnp.sum((comp(k1) / sc) ** 2)
        h0 = jnp.where((d0 < 1e-10) | (d1 < 1e-10), 1e-6, 0.01 * jnp.sqrt(d0 / d1))
        h0 = jnp.minimum(h0, t_end)
        carry0 = (0.0, h0, y0, k1, 1e-4, False, jnp.int64(0), jnp.int64(0), False)

        def to_stop(carry, target):
            def cond(s):
                return (s[0] < target) & (~s[8])

            def body(s):
                t, h, y, k1, fo, lastrej, nacc, nrej, failed = s
                h_free = h
                clipped = t + h >= target
                h = jnp.where(clipped, target - t, h)
                ks = [k1]
                for i in range(5):
                    yi = y + h * sum(a * kk for a, kk in zip(A[i], ks) if a != 0.0)
                    ks.append(rhs(t + Cc[i] * h, yi, freq, es))
                yn = y + h * sum(b * kk for b, kk in zip(B5, ks) if b != 0.0)
                # landing: FSAL derivative AT the landing time (Rust evaluates k7 at t+h
                # and recomputes k1 at the target; equal up to ~1 ulp in t)
                t7 = jnp.where(clipped, target, t + h)
                k7 = rhs(t7, yn, freq, es)
                ks.append(k7)
                ev = h * sum(e * kk for e, kk in zip(E, ks) if e != 0.0)
                scl = atol + rtol * jnp.maximum(jnp.abs(comp(y)), jnp.abs(comp(yn)))
                err = jnp.sqrt(jnp.mean((comp(ev) / scl) ** 2))
                fac11 = err ** (0.2 - 0.04 * 0.75)
                fac = jnp.clip((fac11 / fo ** 0.04) / 0.9, 1.0 / 10.0, 1.0 / 0.2)
                hnew = h / fac
                acc = err <= 1.0
                h_acc = jnp.where(lastrej, jnp.minimum(hnew, h), hnew)
                h_acc = jnp.where(clipped, jnp.maximum(hnew, h_free), h_acc)
                h_rej = h / jnp.minimum(1.0 / 0.2, fac11 / 0.9)
                bad = ~jnp.isfinite(err) | (nacc + nrej >= MAX_ITERS)
                return (jnp.where(acc, jnp.where(clipped, target, t + h), t),
                        jnp.where(acc, h_acc, h_rej),
                        jnp.where(acc, yn, y), jnp.where(acc, k7, k1),
                        jnp.where(acc, jnp.maximum(err, 1e-4), fo), ~acc,
                        nacc + acc.astype(jnp.int64), nrej + (~acc).astype(jnp.int64),
                        failed | bad)

            if UNROLL > 1:
                # several steps per loop iteration (fewer device->host condition checks);
                # a step is applied only while cond holds, so the step sequence is unchanged
                def body_k(s):
                    for _ in range(UNROLL):
                        active = cond(s)
                        new = body(s)
                        s = tuple(jnp.where(active, n_, o_) for n_, o_ in zip(new, s))
                    return s
                carry = lax.while_loop(cond, body_k, carry)
            else:
                carry = lax.while_loop(cond, body, carry)
            return carry, carry[2]

        carry, ys = lax.scan(to_stop, carry0, stops)
        return ys, carry[6], carry[7], carry[6] * 6, carry[8]

    return jax.jit(jax.vmap(solve_one))


def solve(items: Sequence[Dict[str, Any]], rtol: float, atol: float,
          log=print) -> List[np.ndarray]:
    """items: dicts with st (_Static), freq (nlet,), eta (rust_engine._eta_segments of
    the single tone), y0 (dim,), times (sorted, times[0] == 0), stops/rec (landing times:
    outputs and envelope breakpoints; rec = output slot or -1). Returns the states at
    every time, (len(times), dim) each."""
    if os.environ.get("SNAIL_GPU_KERNEL", "jax").lower() == "cuda":
        from snail_solver import cuda_dp5               # fused per-trajectory CUDA kernel
        return cuda_dp5.solve(items, rtol, atol, log=log)
    import jax
    jax.config.update("jax_enable_x64", True)
    st = items[0]["st"]
    n_times = [len(it["times"]) for it in items]
    n_stop = max(len(it["stops"]) for it in items)
    n_out = max(n_times) - 1
    devs = [d for d in jax.devices() if d.platform == "gpu"] or jax.devices()
    order = np.argsort([float(it["times"][-1]) for it in items], kind="stable")
    gpd = int(_GPD) if _GPD else (1 if len(devs) == 1 else 3)
    G = int(min(GROUP, max(16, -(-len(items) // (gpd * len(devs))))))
    nseg = max(len(it["eta"]["seg_t0"]) for it in items)    # one padded shape for all
    wmax = max(int(np.max(np.diff(it["eta"]["seg_off"]))) for it in items)
    groups = [order[i:i + G] for i in range(0, len(order), G)]
    key = (id(st), n_stop, n_out, rtol, atol, G, nseg, wmax)
    if key not in _COMPILED:
        _COMPILED.clear()
        _COMPILED[key] = _build_solver(st, n_stop, n_out, rtol, atol)
    fn = _COMPILED[key]
    t0 = time.perf_counter()

    def pack(grp):
        idx = np.resize(grp, G)                   # pad to a fixed shape (one compile)
        freq = np.stack([items[i]["freq"] for i in idx])
        y0 = np.stack([items[i]["y0"] for i in idx])
        t0s = np.full((G, nseg), np.inf); hs = np.ones((G, nseg))
        nss = np.full((G, nseg), 8, np.int32); tab = np.zeros((G, nseg, wmax), complex)
        stops = np.zeros((G, n_stop)); rec = -np.ones((G, n_stop), np.int32)
        nst = np.zeros(G, np.int32)
        for j, i in enumerate(idx):
            es = items[i]["eta"]
            off = es["seg_off"]; ns_i = np.diff(off)
            for q in range(len(ns_i)):
                t0s[j, q] = es["seg_t0"][q]
                hs[j, q] = (es["seg_t1"][q] - es["seg_t0"][q]) / (ns_i[q] - 1)
                nss[j, q] = ns_i[q]
                tab[j, q, :ns_i[q]] = es["eta_vals"][off[q]:off[q + 1]]
            s_i, r_i = items[i]["stops"], items[i]["rec"]
            stops[j, :len(s_i)] = s_i; stops[j, len(s_i):] = s_i[-1]
            rec[j, :len(s_i)] = r_i
            nst[j] = len(s_i)
        return freq, (t0s, hs, nss, tab), y0, stops, rec, nst

    # Longest groups first, each GPU pulls the next group when it frees up (LPT).
    import queue
    import threading
    work = queue.Queue()
    for grp in sorted(groups, key=lambda g: -max(float(items[i]["times"][-1]) for i in g)):
        work.put(grp)
    done: List[Tuple[Any, Any]] = []
    errors: List[BaseException] = []
    lock = threading.Lock()

    def worker(dev):
        while True:
            try:
                grp = work.get_nowait()
            except queue.Empty:
                return
            try:
                args = [jax.device_put(a, dev) for a in pack(grp)]
                res = jax.block_until_ready(fn(*args))
                res = tuple(np.asarray(x) for x in res)
                with lock:
                    done.append((grp, res))
            except BaseException as e:            # noqa: BLE001 -- re-raised below
                with lock:
                    errors.append(e)
                return

    threads = [threading.Thread(target=worker, args=(d,)) for d in devs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    results: List[Optional[np.ndarray]] = [None] * len(items)
    steps = []
    for grp, (out, nacc, nrej, nfev, failed) in done:
        if failed[:len(grp)].any():
            raise RuntimeError("gpu_rabi: a trajectory failed (non-finite error or step cap)")
        steps.extend(nacc[:len(grp)].tolist())
        for j, i in enumerate(grp):
            r = items[i]["rec"]
            ys = out[j, :len(r)][r >= 0]                 # landings that are output times
            results[i] = np.concatenate([items[i]["y0"][None, :], ys], axis=0)
            assert results[i].shape[0] == n_times[i]
    log(f"  gpu rabi: {len(items)} trajectories in {len(groups)} groups on {len(devs)} "
        f"device(s): {time.perf_counter() - t0:.1f} s (steps/trajectory "
        f"{int(np.min(steps))}-{int(np.max(steps))})")
    return results


# ---------------------------------------------------------------------------
# find_stark_resonance hook
# ---------------------------------------------------------------------------
def _prep_one(a: Tuple) -> Optional[Dict[str, Any]]:
    """Host-side preparation of one `_chevron_worker` argument tuple (runs in a pool)."""
    from snail_solver import rust_engine as RE
    from snail_solver.find_stark_resonance import build_chevron_coupler
    config, eta_op, wp_offset, times, solver, spec_abs_GHz, build_kw = a
    times = np.asarray(times, float)
    if times[0] != 0.0:
        return None
    cpl, _w = build_chevron_coupler(config, eta_op, wp_offset, float(times[-1]),
                                    spec_abs_GHz=spec_abs_GHz, **build_kw)
    if len(cpl._pump_tones) != 1:
        return None
    pk = RE._static_pack(cpl)
    if np.any(pk["l_tone"] > 0):
        return None
    t_end = float(times[-1])
    eta = RE._eta_segments(cpl, t_end)
    bps = [b for b in RE.tone_breakpoints(cpl._pump_tones[0]) if 0.0 < b < t_end]
    stops = np.array(sorted(set(times[times > 0].tolist()) | set(bps)), dtype=float)
    out_slot = {float(x): k for k, x in enumerate(times[1:])}
    rec = np.array([out_slot.get(float(x), -1) for x in stops], np.int32)
    init = [0] * cpl.n_modes; init[1] = 1
    tgt = [0] * cpl.n_modes; tgt[0] = 1
    y0 = np.zeros(int(pk["dim"]), complex); y0[cpl.fock_index(init)] = 1.0
    layout = (tuple(cpl.dims), int(cpl.coupler_index), int(cpl.n_modes))
    return dict(pk=pk, freq=np.asarray(pk["l_freq"], float), eta=eta, y0=y0, times=times,
                stops=stops, rec=rec, init=init, tgt=tgt, layout=layout,
                solver=dict(solver))


def prefetch(args: Sequence[Tuple], log=print, n_jobs: int = 1) -> Dict[bytes, np.ndarray]:
    """Solve the eligible `_chevron_worker` argument tuples on the GPU; return
    {pickled args: population_channels stack} exactly as the worker would."""
    from concurrent.futures import ProcessPoolExecutor
    from snail_solver.find_stark_resonance import build_chevron_coupler, population_channels
    t0 = time.perf_counter()
    if n_jobs > 1 and len(args) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=pool_context()) as pool:
            preps = list(pool.map(_prep_one, args, chunksize=max(1, len(args) // (4 * n_jobs))))
    else:
        preps = [_prep_one(a) for a in args]
    items, keep = [], []
    st: Optional[_Static] = None
    ref = None
    for a, p in zip(args, preps):
        if p is None:
            continue
        if ref is None:
            ref = p
            st = _Static(p["pk"])
        if p["solver"] != ref["solver"] or p["layout"] != ref["layout"] or not st.same(p["pk"]):
            continue
        p["st"] = st
        items.append(p)
        keep.append(a)
    if not items:
        return {}
    log(f"  gpu rabi: prepared {len(items)}/{len(args)} trajectories in "
        f"{time.perf_counter() - t0:.1f} s ({n_jobs} processes)")
    states = solve(items, rtol=float(ref["solver"].get("rtol", 1e-8)),
                   atol=float(ref["solver"].get("atol", 1e-10)), log=log)
    # population channels need only the (shared) mode layout: one reference coupler
    a0 = keep[0]
    cpl0, _ = build_chevron_coupler(a0[0], a0[1], a0[2], float(np.asarray(a0[3])[-1]),
                                    spec_abs_GHz=a0[5], **a0[6])
    return {pickle.dumps(a): population_channels(cpl0, s_, it["init"], it["tgt"])
            for a, it, s_ in zip(keep, items, states)}
