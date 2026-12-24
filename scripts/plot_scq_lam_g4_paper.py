#!/usr/bin/env python
"""Publication PDFs of the scqubits fixed-lambda g4 scan (kf_g4_scan_scq_lam_eta2_2026-12-11).

    plot_scq_lam_g4_paper.py OUT [--lam-rule kf|all] [--lam-tol 0.02] [--thresh 1e-3] [--good 1e-2]

Same data as plot_kf_g4_valid.py (OUT/g4_*/s*of*.jsonl, including the 2026-12-14 refill rows
s*of36gpu.jsonl). Writes OUT/figs/pdf/:
  g4_leak_valid.pdf       leakage vs (w_p, g4)
  g4_leak_overheated.pdf  the same, coupler-truncation points (top_max > --thresh) in red
  g4_leak_threshold.pdf   leakage < --good
  lambda_columns.json     which w_p columns were excluded and why; uncomputed points and the reason

Fixed-lambda columns. lambda_a, lambda_b = |<0~|Phi_S|1~_i>| are fitted to 0.1 with the SNAIL
g3/g4 terms OFF (snail_in_fit False, the TQ/Zhou convention) and the g_n terms are then added; the
rows record the lambda of the full static H. Away from the Kerr-free g4 the SNAIL terms shift the
dressed coupler and lambda drifts. Column rule (--lam-rule):
  kf  (default): keep a w_p column if lambda_a and lambda_b at the Kerr-free g4 = 3.54 MHz are within
       lam_tol (default 2 %) of 0.1. Removes only the qubit-B/coupler crossing.
  all: keep a column only if EVERY g4 row is within lam_tol (first version, 2026-12-22, 10 %: removed
       w_p 0.68-1.61, judged too many by the user).
Excluded columns are hatched. Points with no row inside a kept column are drawn grey; their
recorded calibration error is in lambda_columns.json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flux_plot_style as S                         # noqa: E402
from plot_flux_op_paper import paper_style, W2      # noqa: E402

KF = 3.54                     # Kerr-free g4 (MHz)
Q1 = 3.5                      # qubit A (GHz); branch above: qubit B = Q1 + w_p
FIX = "results/g4_scan/kf_g4_scan_scq_fix_2026-12-14/still_skipped.json"
HOT = "#d7191c"


def load(out):
    rows = {}
    for f in glob.glob(os.path.join(out, "g4_*", "s*of*.jsonl")):
        g4 = round(float(os.path.basename(os.path.dirname(f))[3:].replace("p", ".")), 2)
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                rows[(g4, round(r["w_p_GHz"], 3))] = r
    return rows


def skip_reasons(out):
    """(g4, w_p) -> calibration error, for points that never got a row."""
    why = {}
    srcs = [os.path.join(out, "jobs_A_skipped.json")]
    for p in srcs + [FIX]:
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        if p == FIX:
            j = j.get(os.path.basename(os.path.normpath(out)), {})
        for g, d in j.items():
            for w, m in d.items():
                why[(round(float(g), 2), round(float(w), 3))] = " ".join(m.split())
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--lam-rule", choices=("kf", "all"), default="kf")
    ap.add_argument("--lam-tol", type=float, default=0.02, help="relative tolerance on lambda = 0.1")
    ap.add_argument("--thresh", type=float, default=1e-3, help="overheated: top_max above this")
    ap.add_argument("--good", type=float, default=1e-2)
    ap.add_argument("--eta", default="2.0")
    a = ap.parse_args()
    paper_style()
    os.makedirs(os.path.join(a.out, "figs", "pdf"), exist_ok=True)

    rows = load(a.out)
    why = skip_reasons(a.out)
    g4s = sorted({k[0] for k in rows} | {k[0] for k in why})
    jobs = json.load(open(os.path.join(a.out, "jobs_A.json")))
    ws = sorted({round(w, 3) for w in np.round(np.arange(0.06, 2.5001, 0.01), 3)}
                | {k[1] for k in rows})

    # ---- lambda column cut
    dev = {}
    for (g, w), r in rows.items():
        if a.lam_rule == "kf" and abs(g - KF) > 1e-6:
            continue
        d = max(abs(r["lam_a"] - 0.1), abs(r["lam_b"] - 0.1)) / 0.1
        dev[w] = max(dev.get(w, 0.0), d)
    if a.lam_rule == "kf":          # a column whose Kerr-free point did not calibrate: judge by neighbours
        for w in ws:
            if w not in dev:
                nb = [dev[v] for v in dev if abs(v - w) < 0.0151]
                dev[w] = max(nb) if nb else np.inf
    keep = [w for w in ws if w in dev and dev[w] <= a.lam_tol]
    drop = [w for w in ws if w not in keep]
    missing = [(g, w) for g in g4s for w in ws if (g, w) not in rows]
    miss_kept = [(g, w) for g, w in missing if w in keep]
    miss_drop = [(g, w) for g, w in missing if w not in keep]

    # contiguous dropped ranges
    runs, cur = [], []
    for w in ws:
        if w in drop:
            cur.append(w)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)

    report = {
        "rule": (f"keep a w_p column if |lam_a - 0.1| and |lam_b - 0.1| <= {a.lam_tol} * 0.1 "
                 + ("at the Kerr-free g4 = 3.54 MHz" if a.lam_rule == "kf" else "for every g4 row")),
        "lambda_convention": "lambda fitted to 0.1 with the SNAIL g_n terms off (snail_in_fit False); "
                             "recorded lambda is of the full static H with g3, g4 on",
        "columns_total": len(ws), "columns_kept": len(keep),
        "excluded_ranges_GHz": [[r[0], r[-1]] for r in runs],
        "excluded_columns": {f"{w:.2f}": (round(dev[w], 4) if w in dev else "no rows")
                             for w in drop},
        "points_total": len(g4s) * len(ws), "points_with_rows": len(rows),
        "uncomputed_in_kept_columns": {f"{g:.2f}@{w:.2f}": why.get((g, w), "no row, no recorded reason")
                                       for g, w in miss_kept},
        "uncomputed_in_excluded_columns": {f"{g:.2f}@{w:.2f}": why.get((g, w), "no row, no recorded reason")
                                           for g, w in miss_drop},
    }
    json.dump(report, open(os.path.join(a.out, "figs", "pdf", "lambda_columns.json"), "w"), indent=1)

    # ---- arrays on the full grid; excluded columns NaN
    wi = {w: i for i, w in enumerate(ws)}
    gi = {g: i for i, g in enumerate(g4s)}
    L = np.full((len(g4s), len(ws)), np.nan)
    top = np.full_like(L, np.nan)
    for (g, w), r in rows.items():
        if w in keep:
            L[gi[g], wi[w]] = r["leak"]
            top[gi[g], wi[w]] = r["top_max"]
    M = np.zeros_like(L, bool)              # uncomputed inside kept columns
    for g, w in miss_kept:
        M[gi[g], wi[w]] = True

    def edges(v):
        v = np.asarray(v, float)
        m = 0.5 * (v[1:] + v[:-1])
        return np.r_[v[0] - (m[0] - v[0]), m, v[-1] + (v[-1] - m[-1])]

    ew, eg = edges(ws), edges(g4s)

    def base(ax):
        for r in runs:
            x0, x1 = ew[wi[r[0]]], ew[wi[r[-1]] + 1]
            ax.add_patch(Rectangle((x0, eg[0]), x1 - x0, eg[-1] - eg[0], fc="0.93", ec="0.55",
                                   hatch="////", lw=0.0, zorder=0.5))
        if M.any():
            ax.pcolormesh(ew, eg, np.where(M, 1.0, np.nan), cmap=mcolors.ListedColormap(["0.7"]),
                          rasterized=True, zorder=1)
        ax.axhline(KF, **dict(S.KF_MAP, lw=1.0))
        ax.set_xlim(ew[0], ew[-1]); ax.set_ylim(eg[0], eg[-1])
        ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_minor_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
        ax.set_xlabel(r"Pump frequency $\omega_p/2\pi$ (GHz)")
        ax.set_ylabel(r"SNAIL quartic coefficient $g_4/2\pi$ (MHz)")
        sec = ax.secondary_xaxis("top", functions=(lambda x: x + Q1, lambda x: x - Q1))
        sec.set_xlabel(r"Qubit B frequency $\omega_b/2\pi$ (GHz)")
        sec.xaxis.set_major_locator(MultipleLocator(0.5)); sec.xaxis.set_minor_locator(MultipleLocator(0.1))
        sec.tick_params(direction="in")
        ax.tick_params(top=False)

    lam_lbl = (rf"Excluded: $|\lambda_i - 0.1| > {a.lam_tol * 0.1:g}$"
               + (r" at Kerr-free $g_4$" if a.lam_rule == "kf" else ""))
    common = [Patch(fc="0.93", ec="0.55", hatch="////", lw=0.5, label=lam_lbl),
              Line2D([], [], **dict(S.KF_MAP, lw=1.0), label=rf"Kerr-free $g_4$ = {KF} MHz")]
    if M.any():
        common.insert(1, Patch(color="0.7", label="Not computed"))

    def finish(fig, ax, title, handles, name):
        fig.suptitle(title, y=0.99, va="bottom", fontsize=9.5)
        fig.legend(handles=handles, loc="upper center", ncol=min(3, len(handles)), bbox_to_anchor=(0.5, 0.005))
        p = os.path.join(a.out, "figs", "pdf", name)
        fig.savefig(p)
        plt.close(fig)
        print("  ", p)

    def leak_fig(name, title, blot):
        fig, ax = plt.subplots(figsize=(W2, 3.4))
        base(ax)
        pm = ax.pcolormesh(ew, eg, np.clip(L, S.LEAK_MIN, 1), cmap=S.LEAK_CMAP, norm=S.leak_norm(),
                           rasterized=True, zorder=1)
        h = list(common)
        if blot:
            hot = np.where(top > a.thresh, 1.0, np.nan)
            ax.pcolormesh(ew, eg, hot, cmap=mcolors.ListedColormap([HOT]), rasterized=True, zorder=2)
            nh = int(np.nansum(top > a.thresh)); n = int(np.isfinite(L).sum())
            h.insert(0, Patch(color=HOT, label=rf"Coupler truncation ($P_\mathrm{{top}} > 10^{{{int(np.log10(a.thresh))}}}$; {nh}/{n})"))
        ax.axhline(KF, **dict(S.KF_MAP, lw=1.0), zorder=3)
        cb = fig.colorbar(pm, ax=ax, extend="min", pad=0.015, fraction=0.035, aspect=25)
        cb.set_label("Leakage"); cb.ax.tick_params(which="both", direction="out")
        finish(fig, ax, title, h, name)

    eta = a.eta
    leak_fig("g4_leak_valid.pdf",
             rf"Leakage of the parametric iSWAP versus pump frequency and SNAIL quartic coefficient "
             rf"($|\eta| = {eta}$, $\lambda = 0.1$)", blot=False)
    leak_fig("g4_leak_overheated.pdf",
             rf"Leakage and coupler-truncation regions of the parametric iSWAP ($|\eta| = {eta}$, $\lambda = 0.1$)", blot=True)

    fig, ax = plt.subplots(figsize=(W2 * 0.94, 3.4))
    base(ax)
    G = np.where(np.isfinite(L), (L < a.good).astype(float), np.nan)
    ax.pcolormesh(ew, eg, G, cmap=mcolors.ListedColormap(["#1a1a1a", "#1a9850"]), vmin=0, vmax=1,
                  rasterized=True, zorder=1)
    ax.axhline(KF, **dict(S.KF_MAP, lw=1.0), zorder=3)
    ng, n = int(np.nansum(G)), int(np.isfinite(G).sum())
    h = [Patch(color="#1a9850", label=rf"Leakage $< 10^{{{int(np.log10(a.good))}}}$ ({ng}/{n})"),
         Patch(color="#1a1a1a", label=rf"Leakage $\geq 10^{{{int(np.log10(a.good))}}}$")] + common
    finish(fig, ax, rf"Low-leakage operating region of the parametric iSWAP ($|\eta| = {eta}$, $\lambda = 0.1$)",
           h, "g4_leak_threshold.pdf")

    print(f"columns kept {len(keep)}/{len(ws)}; excluded {report['excluded_ranges_GHz']}")
    print(f"uncomputed points: {len(missing)} ({len(miss_kept)} in kept columns)")
    for k, v in list(report["uncomputed_in_kept_columns"].items()) + \
            list(report["uncomputed_in_excluded_columns"].items()):
        print("  ", k, v[:120])


if __name__ == "__main__":
    main()
