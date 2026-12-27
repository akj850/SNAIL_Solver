"""Fused CUDA DP5(4) backend for the GPU Rabi table (``SNAIL_GPU_KERNEL=cuda``).

Same inputs, outputs and math as :func:`snail_solver.gpu_rabi.solve` (the JAX path): H(t)
by Horner on the letter gather, the Rust/JAX DP5 controller, eta_p(t) from the same
piecewise tables. The kernel (``cuda_kernels/dp5_batch.cu``) runs one thread block per
trajectory, each with its own step size, so a batch is not held to its slowest member
(the JAX vmap runs every trajectory to the batch's maximum step count). Results agree
with the JAX and CPU engines to floating-point summation order (~1e-11 on the states);
step sequences are the same.

The library is compiled on first use with nvcc (``SNAIL_NVCC``, default
/usr/local/cuda/bin/nvcc) for the first visible GPU's architecture and cached under
``~/.cache/snail_solver``. Trajectories are split over all visible GPUs, longest first.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Sequence

import numpy as np

_SRC = os.path.join(os.path.dirname(__file__), "cuda_kernels", "dp5_batch.cu")
_LIB = None
_LOCK = threading.Lock()


def _arch() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.split()[0]
    return "sm_" + out.replace(".", "")


def _lib():
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        src = open(_SRC, "rb").read()
        arch = _arch()
        tag = hashlib.sha1(src + arch.encode()).hexdigest()[:12]
        cache = os.path.join(os.path.expanduser("~"), ".cache", "snail_solver")
        os.makedirs(cache, exist_ok=True)
        so = os.path.join(cache, f"libdp5_{arch}_{tag}.so")
        if not os.path.exists(so):
            nvcc = os.environ.get("SNAIL_NVCC", "/usr/local/cuda/bin/nvcc")
            tmp = f"{so}.{os.getpid()}.tmp"
            subprocess.run([nvcc, "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared",
                            _SRC, "-o", tmp], check=True)
            os.replace(tmp, so)                  # atomic: concurrent builders are safe
        _LIB = C.CDLL(so)
        return _LIB


def _letters(pk: Dict[str, Any]):
    dim = int(pk["dim"]); nlet = len(pk["l_freq"]); ptr = pk["l_ptr"]
    colmap = np.zeros((nlet, dim), np.int32); valmap = np.zeros((nlet, dim), complex)
    for l in range(nlet):
        r_ = pk["l_row"][ptr[l]:ptr[l + 1]]; c_ = pk["l_col"][ptr[l]:ptr[l + 1]]
        if len(np.unique(r_)) != len(r_):
            raise ValueError("cuda_dp5: a letter operator has >1 nonzero in a row")
        colmap[l, r_] = c_; valmap[l, r_] = pk["l_val"][ptr[l]:ptr[l + 1]]
    if np.any(valmap.imag != 0):          # the kernel scales by the real part only
        raise ValueError("cuda_dp5: letter operators must have real entries")
    return colmap, valmap


def _run_chunk(lib, device: int, pk, items, idx, rtol, atol, threads, out, info):
    dim = int(pk["dim"]); nlet = len(pk["l_freq"])
    g = np.asarray(pk["g"], float); nmax = len(g) - 1
    sub = [items[i] for i in idx]; B = len(sub)
    n_stop = max(len(it["stops"]) for it in sub)
    nseg = max(len(it["eta"]["seg_t0"]) for it in sub)
    wmax = max(int(np.max(np.diff(it["eta"]["seg_off"]))) for it in sub)
    freq = np.ascontiguousarray(np.stack([it["freq"] for it in sub]), float)
    y0 = np.ascontiguousarray(np.stack([it["y0"] for it in sub]), complex)
    t0s = np.full((B, nseg), np.inf); hs = np.ones((B, nseg))
    nss = np.full((B, nseg), 8, np.int32); tab = np.zeros((B, nseg, wmax), complex)
    stops = np.zeros((B, n_stop)); nst = np.zeros(B, np.int32)
    for j, it in enumerate(sub):                 # padded exactly as gpu_rabi.solve.pack
        es = it["eta"]; off = es["seg_off"]; ns_i = np.diff(off)
        for q in range(len(ns_i)):
            t0s[j, q] = es["seg_t0"][q]
            hs[j, q] = (es["seg_t1"][q] - es["seg_t0"][q]) / (ns_i[q] - 1)
            nss[j, q] = ns_i[q]; tab[j, q, :ns_i[q]] = es["eta_vals"][off[q]:off[q + 1]]
        s_i = it["stops"]; stops[j, :len(s_i)] = s_i; stops[j, len(s_i):] = s_i[-1]
        nst[j] = len(s_i)
    colmap, valmap = info["letters"]
    ys = np.zeros((B, n_stop, dim), complex)
    nacc = np.zeros(B, np.int64); nrej = np.zeros(B, np.int64); failed = np.zeros(B, np.int32)
    ms = C.c_double(0.0)
    P = lambda a: a.ctypes.data_as(C.c_void_p)
    keep = [np.ascontiguousarray(a) for a in (
        colmap, valmap, np.asarray(pk["l_amp"], float), np.asarray(pk["l_tone"], np.int32),
        np.asarray(pk["l_conj"], np.int32), g, np.asarray(pk["diag"], complex))]
    batch = [np.ascontiguousarray(a) for a in (freq, t0s, hs, nss, tab, y0, stops, nst)]
    rc = lib.dp5_run(C.c_int(device), C.c_int(B), C.c_int(dim), C.c_int(nlet), C.c_int(nmax),
                     *[P(a) for a in keep], C.c_int(nseg), C.c_int(wmax), C.c_int(n_stop),
                     *[P(a) for a in batch], C.c_double(rtol), C.c_double(atol),
                     C.c_int(threads), P(ys), P(nacc), P(nrej), P(failed), C.byref(ms))
    if rc != 0:
        raise RuntimeError(f"cuda_dp5: kernel failed (rc={rc}) on device {device}")
    if failed.any():
        raise RuntimeError("cuda_dp5: a trajectory failed (non-finite error or step cap)")
    for j, i in enumerate(idx):
        r = items[i]["rec"]
        got = ys[j, :len(r)][r >= 0]
        out[i] = np.concatenate([items[i]["y0"][None, :], got], axis=0)
    info["steps"].extend(nacc.tolist())
    info["ms"].append(ms.value)


def solve(items: Sequence[Dict[str, Any]], rtol: float, atol: float,
          log=print) -> List[np.ndarray]:
    """Drop-in for gpu_rabi.solve: states at every output time, (len(times), dim) each."""
    lib = _lib()
    lib.dp5_device_count.restype = C.c_int
    ndev = max(1, int(lib.dp5_device_count()))
    threads = int(os.environ.get("SNAIL_CUDA_THREADS", "128"))
    pk = items[0]["st"].pk if "st" in items[0] else items[0]["pk"]
    t0 = time.perf_counter()
    info = {"letters": _letters(pk), "steps": [], "ms": []}
    order = np.argsort([-float(it["times"][-1]) for it in items], kind="stable")
    chunks = [order[d::ndev] for d in range(ndev)]          # longest first, dealt round-robin
    out: List[Any] = [None] * len(items)
    errs: List[BaseException] = []

    # SNAIL_CUDA_CHUNK caps trajectories per launch (bounds device memory: the states at
    # every landing are kept, ~1.2 MB per trajectory at dim 432); 0 = one launch per GPU
    cap = int(os.environ.get("SNAIL_CUDA_CHUNK", "0"))

    def work(d):
        try:
            idx = chunks[d]
            step = cap if cap > 0 else max(len(idx), 1)
            for k in range(0, len(idx), step):
                _run_chunk(lib, d, pk, items, idx[k:k + step], rtol, atol, threads, out, info)
        except BaseException as e:                         # noqa: BLE001 -- re-raised below
            errs.append(e)

    ths = [threading.Thread(target=work, args=(d,)) for d in range(ndev)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    if errs:
        raise errs[0]
    for i, it in enumerate(items):
        assert out[i].shape[0] == len(it["times"])
    st = info["steps"]
    log(f"  gpu rabi [cuda]: {len(items)} trajectories on {ndev} device(s): "
        f"{time.perf_counter() - t0:.1f} s (kernel {sum(info['ms']) / 1e3:.1f} s summed; "
        f"steps/trajectory {int(np.min(st))}-{int(np.max(st))})")
    return out
