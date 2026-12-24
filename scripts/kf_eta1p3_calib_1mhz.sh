#!/usr/bin/env bash
# Calibrated gates at |eta| = 1.3 at the Kerr-free point (g4 = 3.54 MHz) over the previous 1 MHz
# run's range (2026-12-22, user request: "queue up a run that calibrates gates at eta=1.3 for the
# optimal kerr point on the g4_scan_tq_eta1p3 run but in the frequency range given by the previous
# 1MHz run"; then "Just use the duffing model").
#
# Physics: Kerr-free point of results/g4_scan/kf_g4_scan_tq_eta1p3_2026-11-16 (g4 = 3.54 MHz,
# dressed coupler self-Kerr 0), but with the DUFFING-transmon coupler of
# devices/6Gate4.7SNAIL_kerrfree.json: the calibration path (build_coupler) has no
# transmon-quartic model, and the TQ class has no DRAG.
# Grid: w_p = 1.75 + delta, delta = -0.25..+0.25 GHz at 1 MHz (501 columns), as
# results/calibrated/drag_curve_1MHz_2026-10-23. 16 coupler levels (as the TQ g4 map and the
# |eta| = 2 Kerr-free calibration). Pipeline unchanged: scripts/run_1mhz_wide.sh via
# run_kerrfree_1mhz.sh (per-shard provenance): pass A (bare + ridge chirp, measures chevrons) then
# pass C (chirp + DRAG, replaying pass A's chevrons). CPU grid on 05/06/07/08 (grid.sh).
#
#   OUT=results/calibrated/calib_kf_eta1p3_16lvl_1MHz_2026-12-22 nohup setsid \
#       scripts/kf_eta1p3_calib_1mhz.sh > results/logs/kf_eta1p3_calib_1mhz.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:?set OUT}
NAME=${NAME:-kfe13}
PASSES=${PASSES:-"A C"}
OFFSETS=${OFFSETS:-'-0.25:0.25:501'}
LEVELS=${LEVELS:-16}
ETA=${ETA:-1.3}
FIN_WORKERS=${FIN_WORKERS:-64}

mkdir -p "$OUT/devices"
cp devices/6Gate4.7SNAIL_kerrfree.json "$OUT/devices/" || exit 1
DEV=$OUT/devices/6Gate4.7SNAIL_kerrfree.json

scripts/provenance.sh "$OUT" driver -- "OUT=$OUT scripts/kf_eta1p3_calib_1mhz.sh" \
    || { echo "provenance failed -- not running" >&2; exit 1; }

hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"

echo "[$(ts)] $OUT: eta $ETA, $LEVELS levels, offsets $OFFSETS, passes $PASSES, device $DEV"
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=$NAME COLLECT=$OUT scripts/grid.sh launch OUT=$OUT OFFSETS=$OFFSETS PASSES="$PASSES" \
    DEVICE=$DEV LEVELS=$LEVELS ETA=$ETA scripts/run_kerrfree_1mhz.sh || exit 1
NAME=$NAME COLLECT=$OUT POLL=900 scripts/grid.sh wait
echo "[$(ts)] shards collected; finalize"
OUT=$OUT DEVICE=$DEV WORKERS=$FIN_WORKERS scripts/finalize_5mhz_fine.sh
echo "[$(ts)] done"
