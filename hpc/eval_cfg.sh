#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval_cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_cfg.out
#BSUB -e hpc/logs/eval_cfg.err

# Fold the guidance comparison on a GPU:   bsub < hpc/eval_cfg.sh
#
# What this scores: classifier-free guidance at four scales, classifier guidance at two lambdas,
# the unguided LSTM, and the controls - 100 sequences each, the same 100 the CPU run uses, so the
# pLDDT column lands beside the sequence metrics already in
# results/eval/guidance_comparison_100/summary.csv.
#
# Two sets of controls. `control_real` / `control_shuffled` are the repository's, drawn from all
# three families; `control_real_HU` / `control_shuffled_HU` are real and shuffled HU proteins from
# data/test.csv. Every guided set here targets HU, so the HU controls are the ones to read
# nearest_identity and pLDDT against - a set conditioned on one family is bound to sit closer to
# that family's training proteins than to a three-family mixture.
#
# One set per directory, because eval/compare_structures.py takes `NAME=DIR` and reads DIR/pdb/;
# a single grouped run puts every structure in one pdb/ and cannot be split by set afterwards.
# 900 structures, roughly a second each on a V100 for sequences of this length, plus a few minutes
# to load ESMFold once per set.
#
# Run `bash hpc/setup_env.sh` once before this (environment + the ~8 GB of ESMFold weights).
# The sequence metrics need no GPU and no job at all:
#
#     uv run python eval/eval.py --samples results/sequences/guidance_comparison_100.csv
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
# `bsub < hpc/eval_cfg.sh` runs a spooled copy from ~/.lsbatch, so $0 does not point into the
# repository there. LSF sets LS_SUBCWD to the directory the job was submitted from: submit from
# the repository root. Run directly (bash hpc/eval_cfg.sh), $0 still works.
cd "${LS_SUBCWD:-$(dirname "$0")/..}"
source hpc/env.sh

# hpc/env.sh moves uv's package cache and the ESMFold weights off the home quota, but not the
# Python interpreters uv downloads for .python-version: those go to ~/.local/share/uv/python,
# and on a full home quota the extraction fails with "No space left on device" before any of this
# script runs. UV_CACHE_DIR is already under $BLACKHOLE (or the repository) by now, so put the
# interpreters beside it.
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$UV_CACHE_DIR")/uvpython}"
echo "uv cache:   $UV_CACHE_DIR"
echo "uv python:  $UV_PYTHON_INSTALL_DIR"
echo "weights:    ${HF_HOME:-unset}"

SAMPLES="results/sequences/guidance_comparison_100.csv"
SPLIT_DIR="results/sequences/guidance_split"
# The HU control first: eval/compare_structures.py takes the first set's structures as the
# TM-score panel, and every guided set here targets HU, so real HU proteins are the right panel.
SETS="control_real_HU control_shuffled_HU control_real rnn_unguided cfg_w0 cfg_w1 cfg_w3 cfg_w10 classifier_lambda3 classifier_lambda10"

echo "== GPU"
uv run --group eval python - <<'PY'
import sys

import torch

print(f"torch {torch.__version__}")
if not torch.cuda.is_available():
    sys.exit("No GPU in this job. Submit it with 'bsub < hpc/eval_cfg.sh'.")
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
    # Drop `setting`: one set per file, so the directory name carries it, as eval.py expects.
    group[["sequence"]].to_csv(out / f"{setting}.csv", index=False)
    print(f"  {setting}: {len(group)}")
PY

for NAME in $SETS; do
    CSV="$SPLIT_DIR/$NAME.csv"
    if [ ! -f "$CSV" ]; then
        echo "== $NAME: no $CSV, skipping"
        continue
    fi
    echo "== $NAME -> results/eval/$NAME"
    uv run --group eval python eval/eval.py --samples "$CSV" --out "results/eval/$NAME" --fold
done

# compare_structures.py draws at most 8 sets in one figure and there are ten above, so two
# figures - one per guidance method, each against the controls. Both start with control_real_HU:
# the first set is the TM-score panel, so sharing it keeps median_best_tm comparable across them.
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

compare results/structure_comparison_cfg \
    control_real_HU control_shuffled_HU rnn_unguided cfg_w0 cfg_w1 cfg_w3 cfg_w10
compare results/structure_comparison_classifier \
    control_real_HU control_shuffled_HU control_real rnn_unguided cfg_w3 \
    classifier_lambda3 classifier_lambda10

echo "Done."
echo "  results/eval/<set>/   eval.csv, summary.csv, pdb/"
echo "  results/structure_comparison_cfg/, _classifier/   structures.csv, summary.csv, comparison.png"
