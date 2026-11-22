#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval_rest
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_rest.out
#BSUB -e hpc/logs/eval_rest.err

# Fold the sweep points hpc/eval_cfg.sh leaves out:   bsub < hpc/eval_rest.sh
#
# eval_cfg.sh folds ten sets. This job covers the remaining seven:
# cfg w=2 and w=5, classifier lambda=0, 1, 50 and 100, and the three-family shuffled control.
# lambda=50 and lambda=100 are the interesting ones - the sequence metrics say the samples
# collapse there, and this is what the structures say about it.
#
# Sets already folded are skipped, so this can be submitted after eval_cfg.sh without redoing
# 1000 structures. Delete a directory under results/eval/ to force it to be folded again.
#
# Run `bash hpc/setup_env.sh` once before this (environment + the ~8 GB of ESMFold weights).

set -eu
# `bsub < hpc/eval_rest.sh` runs a spooled copy from ~/.lsbatch, so $0 does not point into the
# repository. LSF sets LS_SUBCWD to the directory the job was submitted from: submit from the
# repository root. Run directly (bash hpc/eval_rest.sh), $0 still works.
cd "${LS_SUBCWD:-$(dirname "$0")/..}"
source hpc/env.sh
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$UV_CACHE_DIR")/uvpython}"

# The committed sample set, uploaded under its own name so that it cannot be confused with - or
# overwritten by - whatever a notebook run last wrote to guidance_comparison_100.csv. Every set
# folded here then comes from the same 1700 sequences as the ten eval_cfg.sh folded.
SAMPLES="${SAMPLES:-results/sequences/guidance_comparison_100_committed.csv}"
SPLIT_DIR="results/sequences/guidance_split_rest"
SETS="cfg_w2 cfg_w5 classifier_lambda0 classifier_lambda1 classifier_lambda50 classifier_lambda100 control_shuffled"

echo "uv cache:   $UV_CACHE_DIR"
echo "weights:    ${HF_HOME:-unset}"
echo "samples:    $SAMPLES"

echo "== GPU"
uv run --group eval python - <<'PY'
import sys

import torch

print(f"torch {torch.__version__}")
if not torch.cuda.is_available():
    sys.exit("No GPU in this job. Submit it with 'bsub < hpc/eval_rest.sh'.")
print(f"  {torch.cuda.get_device_name()}, compute capability "
      f"{'.'.join(str(n) for n in torch.cuda.get_device_capability())}")
PY

echo "== Splitting $SAMPLES into one CSV per setting"
uv run python - "$SAMPLES" "$SPLIT_DIR" <<'PY'
import sys
from pathlib import Path

import pandas as pd

samples, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
table = pd.read_csv(samples)
for setting, group in table.groupby("setting", sort=False):
    group[["sequence"]].to_csv(out / f"{setting}.csv", index=False)
    print(f"  {setting}: {len(group)}")
PY

for NAME in $SETS; do
    CSV="$SPLIT_DIR/$NAME.csv"
    if [ ! -f "$CSV" ]; then
        echo "== $NAME: no $CSV, skipping"
        continue
    fi
    if [ -d "results/eval/$NAME/pdb" ]; then
        echo "== $NAME: already folded, skipping"
        continue
    fi
    echo "== $NAME -> results/eval/$NAME"
    uv run --group eval python eval/eval.py --samples "$CSV" --out "results/eval/$NAME" --fold
done

# compare_structures.py draws at most 8 sets per figure, and the first set is the TM-score panel:
# control_real_HU everywhere, as in eval_cfg.sh, so median_best_tm stays comparable across figures.
# lambda=100 is left out of the figure for want of a slot -
# it tracks lambda=50 closely - but it is folded above, so the table can carry it.
compare() {
    OUT="$1"
    shift
    SET_ARGS=""
    for NAME in "$@"; do
        [ -d "results/eval/$NAME/pdb" ] && SET_ARGS="$SET_ARGS $NAME=results/eval/$NAME"
    done
    if [ -z "$SET_ARGS" ]; then
        echo "== $OUT: none of its sets were folded, skipping"
        return
    fi
    echo "== $OUT"
    uv run --group eval python eval/compare_structures.py --out "$OUT" --sets $SET_ARGS
}

compare results/structure_comparison_cfg_full \
    control_real_HU control_shuffled_HU cfg_w0 cfg_w1 cfg_w2 cfg_w3 cfg_w5 cfg_w10
compare results/structure_comparison_classifier_full \
    control_real_HU control_shuffled_HU classifier_lambda0 classifier_lambda1 \
    classifier_lambda3 classifier_lambda10 classifier_lambda50

echo "Done."
echo "  results/eval/<set>/   eval.csv, summary.csv, pdb/"
echo "  results/structure_comparison_cfg_full/, _classifier_full/"
