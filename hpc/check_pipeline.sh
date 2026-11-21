#!/bin/sh
#BSUB -q gpuv100
#BSUB -J check_pipeline
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/check_pipeline.out
#BSUB -e hpc/logs/check_pipeline.err

# Rebuild every model from scratch and check the pipeline end to end:   bsub < hpc/check_pipeline.sh
#
# 1. smoke_test_cfg.py on an untrained model (shapes, interfaces, guidance arithmetic)
# 2. 02_RNN -> results/rnn.pt, 03_classifier -> results/classifier_head.pt and the lambda sweep,
#    04_classifier_free_guidance -> results/cfg_rnn.pt and the CFG sweep. The executed copies,
#    with their printed output, land in results/executed/.
# 3. eval/diagnose_eos.py: does classifier guidance suppress <EOS>?
# 4. Sequence metrics (no folding) on the regenerated guidance comparison.
#
# Run `bash hpc/setup_env.sh` once before this, and warm nbconvert on the login node with
# `uv run --with nbconvert jupyter nbconvert --version`.

set -eu
cd "${LS_SUBCWD:-$(dirname "$0")/..}"
source hpc/env.sh
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$UV_CACHE_DIR")/uvpython}"
nvidia-smi -L || true

step() { echo; echo "=== $* ($(date +%T))"; }

step "smoke test"
uv run python smoke_test_cfg.py

mkdir -p results/executed results/sequences
for nb in 02_RNN 03_classifier 04_classifier_free_guidance; do
    step "notebook $nb"
    uv run --with nbconvert jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=3600 --output-dir results/executed "notebooks/$nb.ipynb"
done

step "EOS diagnosis"
uv run python eval/diagnose_eos.py

step "guidance comparison, sequence metrics"
uv run python eval/make_guidance_comparison.py
uv run python eval/eval.py --samples results/sequences/guidance_comparison_100.csv

step "done"
