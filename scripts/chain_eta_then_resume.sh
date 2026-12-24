#!/usr/bin/env bash
# Unattended chain (2026-11-05), run with the Kerr-free calibration paused:
#   1. Kerr-free Taylor (g4 = 3.54 MHz) uncalibrated leakage sweep over the FULL range
#      w_p = 10 MHz..2.5 GHz at 1 MHz, |eta| = 1, 1.1, 1.2, 1.3, 1.4, 1.8, 2.2, 2.6 --
#      the same grid as the g4 = 0 sweeps (leak_sweep_24lvl_2026-10-29, _eta1p1_1p2_,
#      _eta1p3_), 24 coupler levels;
#   2. exact SNAIL (alpha = 0.15, 0.20; both at once, half the cores each) at the new
#      |eta| = 1.1, 1.2, 1.4 on the four bands of results/exact_snail_2026-11-04;
#   3. re-launch the paused calibration (results/drag_curve_1MHz_kerrfree_2026-11-04;
#      finished columns are cached and skipped), wait, Phase B + figures.
#
#   nohup setsid scripts/chain_eta_then_resume.sh > results/chain_2026-11-05.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"
NC=$(nproc --all)
KF=results/kerrfree_eta_2026-11-05
EX=results/exact_snail_eta_2026-11-05
BANDS=0.40:0.50:0.002,1.19:1.34:0.002,1.50:1.75:0.002,1.80:1.95:0.002

scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
# grid.sh sync skips results/: push the device files (and READMEs) the sweeps read
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$KF" "$EX" "$h:$PWD/" || exit 1
done

# ---- 1. Kerr-free Taylor, full eta scan --------------------------------------------
echo "[$(ts)] Kerr-free eta scan -> $KF"
NAME=kfeta COLLECT=$KF scripts/grid.sh launch OUT=$KF LEAK_DEVICE=$KF/device.json \
    WP=0.010:2.500:0.001 ETAS=1,1.1,1.2,1.3,1.4,1.8,2.2,2.6 LEVELS=24 \
    scripts/run_leak_sweep.sh || exit 1
NAME=kfeta COLLECT=$KF POLL=600 scripts/grid.sh wait \
    || echo "[$(ts)] kfeta: some shard failed (continuing)"

# ---- 2. exact SNAIL, new eta on the four bands ----------------------------------------
for a in 015 020; do
    echo "[$(ts)] exact alpha=0.$a eta scan -> $EX/alpha$a"
    NAME=exeta$a COLLECT=$EX/alpha$a scripts/grid.sh launch OUT=$EX/alpha$a \
        LEAK_DEVICE=$EX/alpha$a/device.json WP=$BANDS ETAS=1.1,1.2,1.4 LEVELS=24 \
        WORKERS=$(( NC / 2 - 1 )) scripts/run_leak_sweep.sh || exit 1
done
for a in 015 020; do
    NAME=exeta$a COLLECT=$EX/alpha$a POLL=600 scripts/grid.sh wait \
        || echo "[$(ts)] exeta$a: some shard failed (continuing)"
done
echo "[$(ts)] eta scans done"

# ---- 3. resume the calibration ---------------------------------------------------------
OUT=results/drag_curve_1MHz_kerrfree_2026-11-04
DEVICE=devices/6Gate4.7SNAIL_kerrfree.json
LEVELS=12
echo "[$(ts)] resuming calibration -> $OUT"
export NAME=kf1mhz COLLECT=$OUT POLL=600
scripts/grid.sh sync || exit 1
scripts/grid.sh launch "OUT=$OUT DEVICE=$DEVICE LEVELS=$LEVELS scripts/run_kerrfree_1mhz.sh" || exit 1
scripts/grid.sh wait || { echo "[$(ts)] a shard failed; fix and re-launch (cached columns resume)" >&2; exit 1; }
echo "[$(ts)] Phase B + figures -> $OUT/figs_fine"
OUT=$OUT DEVICE=$DEVICE WORKERS=$NC scripts/finalize_5mhz_fine.sh > "$OUT/finalize.log" 2>&1
tail -5 "$OUT/finalize.log"
echo "[$(ts)] finished"
