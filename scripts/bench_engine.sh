#!/usr/bin/env bash
# Reproducible engine benchmark: the same calibrated column (offset -0.248 GHz, eta 1.3, 16/3
# levels, DRAG off) at 2 transmons, gate + 1 and gate + 2 spectators, run three ways:
#   jax-par   SNAIL_GPU_KERNEL=jax,  --jobs 12  (the documented GPU path)
#   cuda-par  SNAIL_GPU_KERNEL=cuda, --jobs 12  (parallel mode)
#   cuda-bat  SNAIL_GPU_KERNEL=cuda, --jobs 1   (batch mode: one core per gate)
# Each size's three runs go side by side on three GPUs; sizes run one after another. Writes
# per-run logs, the host load and GPU state at start and end, and BENCH.md (stage times).
#
# Usage: scripts/bench_engine.sh OUTDIR DEVICE.json GPU_A GPU_B GPU_C
# Spectators are 4.05 / 3.15 GHz with the 2-qubit device's lam/alpha/levels.
set -u
OUT=$1 DEV=$2; GPUS=("$3" "$4" "$5")
mkdir -p "$OUT"
scripts/provenance.sh "$OUT" bench_engine -- "$0 $*" || exit 1
PY=.venv/bin/python
SPECS=("[]" '[{"freq_GHz":4.05}]' '[{"freq_GHz":4.05},{"freq_GHz":3.15}]')
NAMES=(2t s1 s2)
MODES=("jax 12" "cuda 12" "cuda 1")
MTAG=(jax-par cuda-par cuda-bat)
for n in 0 1 2; do
    $PY - "$DEV" "${SPECS[$n]}" "$OUT/device_${NAMES[$n]}.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["spectators"] = json.loads(sys.argv[2])
json.dump(c, open(sys.argv[3], "w"), indent=1)
EOF
    for m in 0 1 2; do
        read -r kern jobs <<< "${MODES[$m]}"
        d=$OUT/${NAMES[$n]}_${MTAG[$m]}; rm -rf "$d"; mkdir -p "$d"
        ( { echo "start $(date +%s) load $(cut -d' ' -f1 /proc/loadavg)";
            nvidia-smi -i "${GPUS[$m]}" --query-gpu=memory.used,utilization.gpu --format=csv,noheader; } > "$d/host.txt"
          t0=$(date +%s)
          env SNAIL_ENGINE=rust SNAIL_GPU_RABI=1 SNAIL_GPU_KERNEL=$kern CUDA_VISIBLE_DEVICES=${GPUS[$m]} \
              XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 \
              $PY -m snail_solver.subharmonic_gate_scan --device "$OUT/device_${NAMES[$n]}.json" \
              --branch above --coupler-levels 16 --amp-points 41 --wp-points 41 --tg-points 9 \
              --chirp-max-passes 200 --max-drag-iters 12 --t1-us 50 --t2-us 50 \
              --drag-decouple-fallback --keep-origin --target-eta 1.3 --residual-cap 1 \
              --column-workers 1 --jobs "$jobs" --max-drag-channels 0 --envelope-m 3 \
              --offsets=-0.248 --outdir "$d/col" --out "$d/col/col.h5" > "$d/run.log" 2>&1 < /dev/null
          echo "rc=$? wall=$(( $(date +%s) - t0 ))s" >> "$d/run.log"
          echo "end $(date +%s) load $(cut -d' ' -f1 /proc/loadavg)" >> "$d/host.txt" ) &
    done
    wait
done
$PY - "$OUT" <<'EOF'
import re, sys, os, datetime as dt
out = sys.argv[1]
def secs(a, b):
    f = lambda s: dt.datetime.strptime(s, "%H:%M:%S")
    return (f(b) - f(a)).seconds
rows = []
for name in ("2t", "s1", "s2"):
    for mode in ("jax-par", "cuda-par", "cuda-bat"):
        log = open(os.path.join(out, f"{name}_{mode}", "run.log")).read()
        ts = lambda pat: (re.search(r"^(\d\d:\d\d:\d\d)  " + pat, log, re.M) or [None, None])[1]
        t_rabi, t_1b, t_4, t_done = ts(r"step 1:"), ts(r"step 1b"), ts(r"step 4"), ts(r"done:")
        t_f = (re.search(r"^(\d\d:\d\d:\d\d)\s+F=", log, re.M) or [None, None])[1]
        col = re.search(r"chan\s+([\d.]+)s", log); wall = re.search(r"wall=(\d+)s", log)
        F = re.search(r"F=([\d.]+)", log)
        st = lambda a, b: f"{secs(a, b)}" if a and b else "-"
        rows.append(f"| {name} | {mode} | {st(t_rabi, t_1b)} | {st(t_1b, t_4)} | {st(t_4, t_done)} | "
                    f"{st(t_done, t_f)} | {col.group(1) if col else '-'} | {wall.group(1) if wall else '-'} | "
                    f"{F.group(1) if F else 'FAILED'} |")
hdr = ("| size | mode | Rabi (s) | chirp+step3 (s) | length+fine+ablation (s) | final score (s) "
       "| column (s) | wall (s) | F |\n|---|---|---|---|---|---|---|---|---|")
open(os.path.join(out, "BENCH.md"), "w").write(hdr + "\n" + "\n".join(rows) + "\n")
print(hdr); print("\n".join(rows))
EOF
