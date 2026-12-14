#!/bin/zsh
# Qwen3.6-35B-A3B pilot: waits for the download, prepares the model, then runs the grid after the OLMoE grid.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=work/logs

until grep -q 'exit=' $LOG/dl-qwen36.log; do sleep 30; done
grep -q 'exit=0' $LOG/dl-qwen36.log || { echo "download failed"; exit 1; }

[ -f work/models/qwen36/bf16.gguf ] || $PY scripts/cps.py convert qwen36
[ -f work/models/qwen36/imatrix.gguf ] || $PY scripts/cps.py imatrix qwen36 --chunks 200
# quantisation (CPU) runs alongside the reference logits (GPU)
$PY scripts/cps.py quantize qwen36 q4_k iq2_s iq3_s iq2_xs q6_k > $LOG/quantize-qwen36.log 2>&1 &
QPID=$!
[ -f work/models/qwen36/base-wiki-c1024.kld ] || $PY scripts/cps.py base qwen36 --chunks 64
wait $QPID

# one GPU job at a time for the grids
until grep -q 'exit=' $LOG/grid-olmoe.log 2>/dev/null; do sleep 30; done
$PY scripts/cps.py grid qwen36 --tag pilot-qwen36-wiki --types q4_k iq2_s iq2_xs iq3_s q6_k --fracs 0.25 0.5 0.125
echo "pipeline done"
