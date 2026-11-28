#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval_guided
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 8:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_guided.out
#BSUB -e hpc/logs/eval_guided.err

# Fold-similarity numbers for the FFNN classifier sweep:   bsub < hpc/eval_guided.sh
#
# What is missing and why. The group's sweep (results/eval/guided_lambda*/, 500 sequences per
# lambda, merged 2026-11-26) was folded, so it has mean_plddt, but it has never been through
# eval/compare_structures.py: it has no best TM, no `same fold`, no pairwise TM and no per-residue
# profile. This job computes those metrics for the 500-sequence sets.
#
# The fold comparisons test whether high lambda reaches the HU *fold* or
# merely something ESMFold is confident about - pLDDT alone cannot say, and lambda = 50 and 100
# sit at 91 while the old sweep collapsed to 49.6 and 35.9. And whether strong guidance narrows
# diversity, which the identity spread hints at (the quartiles close from both ends at
# lambda = 100) and only pairwise TM measures.
#
# ---------------------------------------------------------------------------------------------
# The structures are not in this checkout, so this job refolds them.
#
# results/ is gitignored apart from the sample CSVs, so the group's commit brought their eval.csv
# and summary.csv but not their 3000 PDB files; the `pdb` column in their eval.csv points into
# their own blackhole scratch, not ours. The sequences themselves did travel, in the `sequence`
# column of each committed eval.csv, so this script writes them back out and folds them here.
# Row order is preserved, which is what makes eval.py's sample_<i> ids line up with theirs.
#
# A refold goes to results/eval/guided_lambda<L>_refold/, never to the committed directory:
# eval.py overwrites eval.csv and summary.csv in its --out, and those two files are the record
# the docs quote. If a checkout does have the original pdb/ - theirs does - that directory is
# used as it stands and nothing is refolded.
#
# Refolding reproduces structures from identical sequences rather than copying them, so the job
# prints its own mean pLDDT next to the committed one per lambda. They should agree to about a
# tenth of a point. If they do not, something differs between the two environments and the TM
# numbers from this run should not be mixed into the same table as their pLDDT.
#
# ---------------------------------------------------------------------------------------------
# Run `bash hpc/setup_env.sh` once before this (environment + the ~8 GB of ESMFold weights).
#
# This needs hpc/eval_cfg.sh to have run in the same checkout, for the two HU controls. The first
# set given to compare_structures.py is the TM-score panel, and keeping control_real_HU first with
# the default --seed 0 is what makes median_best_tm comparable with the figures already in the
# docs. The job aborts rather than silently drawing its panel from somewhere else.
#
# With every pdb/ already present this is pure CPU work (structural alignment, --workers cores),
# so it can go to a CPU queue instead: drop the -q/-gpu lines, or run `bash hpc/eval_guided.sh`
# on a node with the environment. The GPU check below is skipped when nothing needs folding.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
# `bsub < hpc/eval_guided.sh` runs a spooled copy from ~/.lsbatch, so $0 does not point into the
# repository there. LSF sets LS_SUBCWD to the directory the job was submitted from: submit from
# the repository root. Run directly (bash hpc/eval_guided.sh), $0 still works.
cd "${LS_SUBCWD:-$(dirname "$0")/..}"
source hpc/env.sh
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$UV_CACHE_DIR")/uvpython}"

LAMBDAS="${LAMBDAS:-0 1 3 10 50 100}"
SPLIT_DIR="results/sequences/guided_split"
OUT="${OUT:-results/structure_comparison_guided}"
PANEL="control_real_HU"
CONTROL="control_shuffled_HU"

echo "uv cache:   $UV_CACHE_DIR"
echo "weights:    ${HF_HOME:-unset}"
echo "lambdas:    $LAMBDAS"

# Check the shared HU controls before starting the folding jobs.
for NAME in "$PANEL" "$CONTROL"; do
    if [ ! -d "results/eval/$NAME/pdb" ]; then
        echo "error: results/eval/$NAME/pdb is missing." >&2
        echo "  Run 'bsub < hpc/eval_cfg.sh' in this checkout first to fold both HU controls." >&2
        exit 1
    fi
done

# Which sets still need folding, and where each one's structures are to be read from.
NEED_FOLD=""
for L in $LAMBDAS; do
    if [ ! -d "results/eval/guided_lambda$L/pdb" ]; then
        NEED_FOLD="$NEED_FOLD $L"
    fi
done

if [ -n "$NEED_FOLD" ]; then
    echo "== GPU (folding needed for lambda:$NEED_FOLD)"
    uv run --group eval python - <<'PY'
import sys

import torch

print(f"torch {torch.__version__}")
if not torch.cuda.is_available():
    sys.exit("No GPU in this job. Submit it with 'bsub < hpc/eval_guided.sh'.")
print(f"  {torch.cuda.get_device_name()}, compute capability "
      f"{'.'.join(str(n) for n in torch.cuda.get_device_capability())}")
PY

    echo "== Recovering the sequences from the committed eval.csv files"
    uv run python - "$SPLIT_DIR" $NEED_FOLD <<'PY'
import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for lam in sys.argv[2:]:
    src = Path(f"results/eval/guided_lambda{lam}/eval.csv")
    table = pd.read_csv(src)
    # Row order is the id order (sample_0, sample_1, ...), so writing the column as it stands is
    # what makes eval.py hand the same id to the same sequence. Assert it rather than trust it:
    # a mismatch would silently misalign every nearest_identity in the figure's panel A.
    expected = [f"sample_{i}" for i in range(len(table))]
    if list(table["id"]) != expected:
        sys.exit(f"{src}: ids are not sample_0..sample_{len(table) - 1} in order; "
                 "the refold would not line up with the committed metrics")
    table[["sequence"]].to_csv(out / f"guided_lambda{lam}.csv", index=False)
    print(f"  guided_lambda{lam}: {len(table)} sequences")
PY

    for L in $NEED_FOLD; do
        CSV="$SPLIT_DIR/guided_lambda$L.csv"
        echo "== folding guided_lambda$L -> results/eval/guided_lambda${L}_refold"
        uv run --group eval python eval/eval.py --samples "$CSV" \
            --out "results/eval/guided_lambda${L}_refold" --fold
    done

    echo "== mean pLDDT: this run against the committed numbers"
    uv run python - $NEED_FOLD <<'PY'
import sys
from pathlib import Path

import pandas as pd

worst = 0.0
for lam in sys.argv[1:]:
    theirs = pd.read_csv(f"results/eval/guided_lambda{lam}/summary.csv")
    ours = pd.read_csv(f"results/eval/guided_lambda{lam}_refold/summary.csv")
    a, b = float(theirs.mean_plddt.iloc[0]), float(ours.mean_plddt.iloc[0])
    worst = max(worst, abs(a - b))
    print(f"  lambda {lam:>3}: committed {a:7.2f}   this run {b:7.2f}   difference {b - a:+.2f}")
print(f"\nlargest difference {worst:.2f} pLDDT")
if worst > 0.5:
    print("WARNING: ESMFold did not reproduce the committed pLDDT. The TM numbers from this run\n"
          "         describe different structures, so do not put them in a table beside the\n"
          "         committed pLDDT column without saying so.")
else:
    print("The refold reproduces the committed pLDDT, so its TM numbers belong to the same\n"
          "structures the docs already describe.")
PY
fi

# NAME=DIR for compare_structures.py: the committed directory where its structures survived, the
# refold otherwise. The name left of the = is the figure label either way, so the output reads the
# same however the structures got here.
SET_ARGS="$PANEL=results/eval/$PANEL $CONTROL=results/eval/$CONTROL"
for L in $LAMBDAS; do
    if [ -d "results/eval/guided_lambda$L/pdb" ]; then
        SET_ARGS="$SET_ARGS guided_lambda$L=results/eval/guided_lambda$L"
    elif [ -d "results/eval/guided_lambda${L}_refold/pdb" ]; then
        SET_ARGS="$SET_ARGS guided_lambda$L=results/eval/guided_lambda${L}_refold"
    else
        echo "note: guided_lambda$L has no structures and is left out of the comparison" >&2
    fi
done

# Eight sets is compare_structures.py's limit for one figure, and the two controls plus six
# lambdas is exactly eight. Adding a seventh lambda means dropping a control or splitting the
# figure, as hpc/eval_cfg.sh does.
echo "== $OUT"
echo "   sets:$SET_ARGS"
uv run --group eval python eval/compare_structures.py --out "$OUT" --sets $SET_ARGS

echo "Done."
echo "  $OUT/structures.csv   one row per structure: best_tm, secondary structure, compactness"
echo "  $OUT/summary.csv      one row per set: median_best_tm, frac_same_fold, pairwise TM"
echo "  $OUT/comparison.png   the three panels"
