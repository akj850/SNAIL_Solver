#!/usr/bin/env python
"""Publication PDFs for the SNAIL flux operating-point study (same data as plot_flux_op_map.py,
plot_flux_op_ablation.py and plot_flux_gate_time.py, paper layout).

    plot_flux_op_paper.py OUT [--table CSV]

Writes OUT/figs/pdf/:
  map_eta_<e>.pdf             leakage | transfer vs (w_p, Phi_ext/Phi_0), one per |eta|
  summary_vs_flux.pdf         usable-w_p fraction and best leakage vs flux
  gate_time_vs_flux.pdf       nominal t_g vs flux (full range | simulated window)
  ablation_summary.pdf        usable-w_p fraction vs flux per SNAIL-order model, per |eta|
  ablation_dleak_eta_<e>.pdf  leak(truncated)/leak(full) vs (w_p, Phi_ext/Phi_0)

Layout: no titles (captions go in the paper), panel letters, 7.0 in (two-column) width, serif
mathtext (STIX), TrueType fonts embedded, heat maps rasterized inside vector axes. The flux axis is
a true Phi_ext/Phi_0 axis: each simulated row is a cell spanning the midpoints to its neighbours.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import flux_plot_style as S                      # noqa: E402
from plot_flux_op_map import load as load_rows   # noqa: E402
from snail_solver.tune_up import nominal_t_g     # noqa: E402

W2 = 7.0                      # two-column figure width (in)
PHI = r"$\Phi_\mathrm{ext}/\Phi_0$"
WP = r"$\omega_p/2\pi$ (GHz)"
KF_LINE = dict(color=S.BLUE, lw=1.0, ls="--")
SNAIL_LINE = dict(ls="--", color="white", lw=0.9, path_effects=[
    matplotlib.patheffects.Stroke(linewidth=1.8, foreground="black", alpha=0.7),
    matplotlib.patheffects.Normal()])
MODELS = [("g34", "map_g34", r"$g_3, g_4$", S.ORANGE),
          ("g345", "map_g345", r"$g_3$–$g_5$", S.AQUA),
          ("g3456", "map", r"$g_3$–$g_6$", S.BLUE)]


def paper_style():
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "legend.handlelength": 1.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "image.interpolation": "nearest",
    })


def letter(ax, s, box=False):
    ax.text(0.015, 0.975, f"({s})", transform=ax.transAxes, ha="left", va="top", fontsize=9,
            fontweight="bold", color="black",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0) if box else None)


def edges(v):
    v = np.asarray(v, float)
    m = 0.5 * (v[1:] + v[:-1])
    return np.r_[v[0] - (m[0] - v[0]), m, v[-1] + (v[-1] - m[-1])]


def flux_axis(ax, phis):
    ax.set_ylim(edges(phis)[0], edges(phis)[-1])
    ax.yaxis.set_major_locator(MultipleLocator(0.04))
    ax.yaxis.set_minor_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))


def heat(ax, wps, phis, Z, **kw):
    im = ax.pcolormesh(edges(wps), edges(phis), Z, shading="flat", rasterized=True,
                       linewidth=0, **kw)
    ax.set_xlim(0, 2.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    flux_axis(ax, phis)
    return im


def save(fig, out, name):
    p = os.path.join(out, "figs", "pdf", name)
    fig.savefig(p)
    plt.close(fig)
    print("  ", p)


def meta_of(out):
    meta = json.load(open(os.path.join(out, "devices", "flux_rows.json")))
    byTag = {r["tag"]: r for r in meta["rows"]}
    kf = [r["phi"] for r in meta["rows"] if abs(r["K_MHz"]) < 0.5]
    return meta, byTag, kf


def grid(out, sub, eta_dir, byTag):
    dirs = sorted(glob.glob(os.path.join(out, sub, eta_dir, "phi_*")),
                  key=lambda d: byTag[os.path.basename(d)]["phi"])
    data = [(os.path.basename(d), load_rows(d)) for d in dirs]
    return [(t, r) for t, r in data if r]


def to_arrays(data, byTag, wps=None):
    if wps is None:
        wps = sorted({r["w_p_GHz"] for _, rs in data for r in rs})
    wi = {round(w, 6): i for i, w in enumerate(wps)}
    L = np.full((len(data), len(wps)), np.nan)
    T = np.full_like(L, np.nan)
    for j, (_, rs) in enumerate(data):
        for r in rs:
            i = wi.get(round(r["w_p_GHz"], 6))
            if i is not None:
                L[j, i], T[j, i] = r["leak"], r["transfer"]
    return [byTag[t]["phi"] for t, _ in data], wps, L, T


# ---------------------------------------------------------------- maps
def maps(out, meta, byTag, kf):
    q1 = meta["q1_GHz"]
    summary = {}
    for ed in sorted(glob.glob(os.path.join(out, "map", "eta_*"))):
        eta = float(os.path.basename(ed)[4:].replace("p", "."))
        data = grid(out, "map", os.path.basename(ed), byTag)
        if not data:
            continue
        phis, wps, L, T = to_arrays(data, byTag)
        summary[eta] = (phis, wps, L, T)

        fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True,
                                gridspec_kw=dict(wspace=0.32))
        im0 = heat(axs[0], wps, phis, np.clip(L, S.LEAK_MIN, 1), cmap=S.LEAK_CMAP, norm=S.leak_norm())
        im1 = heat(axs[1], wps, phis, T, cmap=S.TRANSFER_CMAP, vmin=0, vmax=1)
        xs = [byTag[t]["freq_GHz"] - q1 for t, _ in data]
        for ax in axs:
            ax.plot(xs, phis, **SNAIL_LINE)
            for p in kf:
                ax.axhline(p, **KF_LINE)
            ax.set_xlabel(WP)
        axs[0].set_ylabel(PHI)
        c0 = fig.colorbar(im0, ax=axs[0], extend="min", pad=0.02, fraction=0.06, aspect=22)
        c0.set_label(r"Leakage")
        c0.ax.tick_params(which="both", direction="out", right=True)
        c1 = fig.colorbar(im1, ax=axs[1], pad=0.02, fraction=0.06, aspect=22)
        c1.set_label(r"$|01\rangle\!\rightarrow\!|10\rangle$ transfer")
        c1.ax.tick_params(direction="out")
        c1.set_ticks([0, 0.25, 0.5, 0.75, 1])
        letter(axs[0], "a", True); letter(axs[1], "b", True)
        snail_h = (Line2D([], [], color="black", lw=1.8, alpha=0.7),
                   Line2D([], [], color="white", lw=0.9, ls="--"))
        fig.legend([snail_h, Line2D([], [], **KF_LINE)],
                   [r"$\omega_{q_2}$ = SNAIL frequency", "Kerr-free bias"],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.9))
        save(fig, out, f"map_eta_{eta:.1f}".replace(".", "p") + ".pdf")
    return summary


def summary_fig(out, summary, kf):
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.28))
    cmap = plt.get_cmap("Blues")
    es = sorted(summary)
    for i, eta in enumerate(es):
        phis, wps, L, T = summary[eta]
        good = 100 * np.nanmean((L < 1e-3) & (T > 0.9), axis=1)
        best = np.nanmin(np.where(T > 0.9, L, np.nan), axis=1)
        c = cmap(0.35 + 0.65 * i / max(1, len(es) - 1))
        axs[0].plot(phis, good, "o-", color=c, label=f"{eta:.1f}")
        axs[1].semilogy(phis, best, "o-", color=c)
    allphi = sorted({p for e in es for p in summary[e][0]})
    for ax in axs:
        for p in kf:
            ax.axvline(p, **dict(KF_LINE, color=S.KF_COLOR, ls=":"))
        ax.set_xlabel(PHI)
        ax.set_xlim(allphi[0] - 0.004, allphi[-1] + 0.004)
        ax.xaxis.set_major_locator(MultipleLocator(0.04))
        ax.xaxis.set_minor_locator(MultipleLocator(0.01))
    axs[0].set_ylim(bottom=0)
    axs[0].set_ylabel(r"Usable $\omega_p$ (%)")
    axs[1].set_ylabel(r"Best leakage (transfer $>0.9$)")
    letter(axs[0], "a"); letter(axs[1], "b")
    axs[1].legend(*axs[0].get_legend_handles_labels(), title=r"$|\eta|$", loc="center left", bbox_to_anchor=(1.01, 0.5),
                  title_fontsize=7)
    save(fig, out, "summary_vs_flux.pdf")


# ---------------------------------------------------------------- gate time
def gate_time(out, table, template, kf_phi=0.54534, window=(0.52, 0.70),
              etas=(1.3, 1.5, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0)):
    d = np.genfromtxt(table, delimiter=",", skip_header=1, names=True)
    m = (d["phi_ext_over_2pi"] > 0.5) & (d["phi_ext_over_2pi"] < 1.0) & (d["g3_MHz"] > 1.0)
    x, g3 = d["phi_ext_over_2pi"][m], d["g3_MHz"][m]
    dev = json.load(open(template))["device"]

    def tg(g, e):
        return float(nominal_t_g(dict(dev, g3_GHz=float(g) / 1e3), e))

    T = np.array([[tg(g, e) for g in g3] for e in etas])
    g3_kf = float(np.interp(kf_phi, x, g3))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.25))
    cmap = plt.get_cmap("Blues")
    sel = (x >= window[0] - 1e-9) & (x <= window[1] + 1e-9)
    for i, e in enumerate(etas):
        c = cmap(0.35 + 0.65 * i / max(1, len(etas) - 1))
        a0.semilogy(x, T[i], color=c, label=f"{e:.1f}")
        a1.plot(x[sel], T[i][sel], color=c)
        a1.plot([kf_phi], [tg(g3_kf, e)], "o", ms=3.5, color=c, mec="white", mew=0.6, zorder=5)
    a0.axvspan(*window, color="0.88", lw=0, zorder=0)
    for ax in (a0, a1):
        ax.axvline(kf_phi, color=S.KF_COLOR, lw=0.9, ls=":")
        ax.set_xlabel(PHI)
    a0.yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000]))
    a0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a0.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    a0.set_ylabel(r"$t_g$ (ns)")
    a1.set_xlim(window[0] - 0.004, window[1] + 0.004)
    a1.xaxis.set_major_locator(MultipleLocator(0.04))
    a1.xaxis.set_minor_locator(MultipleLocator(0.01))
    a1.set_ylabel(r"$t_g$ (ns)")
    letter(a0, "a"); letter(a1, "b")
    a1.legend(*a0.get_legend_handles_labels(), title=r"$|\eta|$", loc="center left",
              bbox_to_anchor=(1.01, 0.5), title_fontsize=7)
    save(fig, out, "gate_time_vs_flux.pdf")


# ---------------------------------------------------------------- ablation
def ablation(out, byTag, kf):
    etas = sorted({os.path.basename(p) for _, sub, _, _ in MODELS
                   for p in glob.glob(os.path.join(out, sub, "eta_*"))})
    summ = {}
    for et in etas:
        data = {}
        for key, sub, _, _ in MODELS:
            g = grid(out, sub, et, byTag)
            if g:
                data[key] = {t: {round(r["w_p_GHz"], 6): (r["leak"], r["transfer"]) for r in rs}
                             for t, rs in g}
        if len(data) < 3:
            continue
        tags = sorted(set.intersection(*[set(v) for v in data.values()]), key=lambda t: byTag[t]["phi"])
        common = {t: sorted(set.intersection(*[set(data[k][t]) for k in data])) for t in tags}
        summ[float(et[4:].replace("p", "."))] = (data, tags, common)
    if not summ:
        print("  no ablation overlap")
        return

    n = len(summ)
    cols = 3
    rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(W2, 1.75 * rows + 0.3), sharex=True, sharey=True,
                            squeeze=False, gridspec_kw=dict(wspace=0.08, hspace=0.12))
    for k, (ax, eta) in enumerate(zip(axs.flat, sorted(summ))):
        data, tags, common = summ[eta]
        phis = [byTag[t]["phi"] for t in tags]
        for key, _, label, color in MODELS:
            frac = [100 * np.mean([(data[key][t][w][0] < 1e-3) and (data[key][t][w][1] > 0.9)
                                   for w in common[t]]) for t in tags]
            ax.plot(phis, frac, "o-", ms=2.5, lw=1.0, color=color, label=label)
        for p in kf:
            ax.axvline(p, color="0.45", lw=0.8, ls=":")
        ax.text(0.97, 0.94, rf"$|\eta| = {eta:.1f}$", transform=ax.transAxes, ha="right", va="top")
        letter(ax, "abcdefghi"[k])
        ax.set_ylim(-0.15, None)
        ax.xaxis.set_major_locator(MultipleLocator(0.04))
        ax.xaxis.set_minor_locator(MultipleLocator(0.01))
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    for ax in axs[-1, :]:
        ax.set_xlabel(PHI)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Usable $\omega_p$ (%)")
    h, lab = axs[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color="0.45", lw=0.8, ls=":"))
    lab.append("Kerr-free bias")
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.9))
    save(fig, out, "ablation_summary.pdf")

    for eta in sorted(summ):
        data, tags, common = summ[eta]
        wps = sorted({w for t in tags for w in common[t]})
        wi = {w: i for i, w in enumerate(wps)}
        phis = [byTag[t]["phi"] for t in tags]
        fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
        for k, (ax, (key, _, label, _)) in enumerate(zip(axs, MODELS[:2])):
            R = np.full((len(tags), len(wps)), np.nan)
            for j, t in enumerate(tags):
                for w in common[t]:
                    R[j, wi[w]] = np.log10(max(data[key][t][w][0], 1e-9) /
                                           max(data["g3456"][t][w][0], 1e-9))
            im = heat(ax, wps, phis, R, cmap="RdBu_r", vmin=-2, vmax=2)
            for p in kf:
                ax.axhline(p, color="black", lw=0.9, ls=":")
            ax.set_xlabel(WP)
            ax.text(0.985, 0.975, label + r" vs $g_3$–$g_6$", transform=ax.transAxes, ha="right",
                    va="top", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2))
            letter(ax, "ab"[k], True)
        axs[0].set_ylabel(PHI)
        cb = fig.colorbar(im, ax=list(axs), extend="both", pad=0.015, fraction=0.04, aspect=22)
        cb.set_ticks([-2, -1, 0, 1, 2])
        cb.ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: {-2: r"$10^{-2}$", -1: r"$10^{-1}$", 0: r"$1$", 1: r"$10$", 2: r"$10^{2}$"}
            .get(int(round(v)), "")))
        cb.ax.tick_params(direction="out")
        cb.set_label(r"$P_\mathrm{leak}^\mathrm{trunc}/P_\mathrm{leak}^\mathrm{full}$")
        save(fig, out, f"ablation_dleak_eta_{eta:.1f}".replace(".", "p") + ".pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--table", default=None, help="SNAIL g_n table (default: the copy in OUT)")
    ap.add_argument("--template",
                    default="results/g4_scan/kf_g4_scan_tq_g3_100_eta2_2026-11-30/template_device.json")
    a = ap.parse_args()
    paper_style()
    os.makedirs(os.path.join(a.out, "figs", "pdf"), exist_ok=True)
    meta, byTag, kf = meta_of(a.out)
    table = a.table or os.path.join(a.out, os.path.basename(meta["table"]))
    summary = maps(a.out, meta, byTag, kf)
    if summary:
        summary_fig(a.out, summary, kf)
    gate_time(a.out, table, a.template)
    ablation(a.out, byTag, kf)


if __name__ == "__main__":
    main()
