#!/bin/bash
# usage: queue_shadow.sh <parallel columns> <jobs each> <delta> [delta...]
# Runs each column (skips ones with a shadow json already), N at a time; blocks until done.
P=$1; J=$2; shift 2
R=results/calibrated/calib_kf_eta1p3_16lvl_1MHz_2026-12-22
cd "$(dirname "$0")/.."
run_one() {
  d=$1; tag=dm${d/./p}
  [ -s results/shadow/$tag/columns/col_${tag}_eta1p3.json ] && { echo "skip $tag"; return; }
  t0=$(date +%s)
  SNAIL_ENGINE=rust .venv/bin/python -m snail_solver.subharmonic_gate_scan \
    --device $R/devices/6Gate4.7SNAIL_kerrfree.json --branch above --coupler-levels 16 \
    --amp-points 41 --wp-points 41 --tg-points 9 --chirp-max-passes 200 --max-drag-iters 12 \
    --t1-us 50 --t2-us 50 --drag-decouple-fallback --keep-origin --target-eta 1.3 --residual-cap 1 \
    --column-workers 1 --jobs $J --max-drag-channels 0 --envelope-m 3 --offsets=-$d \
    --outdir results/shadow/$tag --out results/shadow/$tag/shadow.h5 \
    > /tmp/akj-shadow-$tag.log 2>&1 < /dev/null
  rc=$?
  echo "$(date +%T) $tag exit=$rc $(( $(date +%s) - t0 ))s"
}
export -f run_one; export R J
printf '%s\n' "$@" | xargs -P "$P" -I{} bash -c 'run_one {}'
echo "QUEUE DONE $(date +%T)"
