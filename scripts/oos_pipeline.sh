#!/bin/zsh
# Out-of-sample model, frozen grid v1:
# prepare, run the instrument tests, then the grid and the top-k baseline.
# Usage: oos_pipeline.sh MODEL REPLAY_BIAS "POLICIES"
#   REPLAY_BIAS: factor:protect of the biased replay configuration (2:2, or 2:1 for top-k <= 4)
#   POLICIES:    factor:protect list for the grid
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=$1
RB=$2
POL=(${=3})
FRACS=(0.125 0.25 0.375 0.5 0.75)
D=work/models/$M

[ -f $D/bf16.gguf ] || $PY scripts/cps.py convert $M
[ -f $D/imatrix.gguf ] || $PY scripts/cps.py imatrix $M --chunks 200
$PY scripts/cps.py quantize $M q6_k q4_k iq3_s iq2_s iq2_xs
[ -f $D/base-wiki-c1024.kld ] || $PY scripts/cps.py base $M --chunks 64
[ -f $D/base-wiki-c1024-n2.kld ] || $PY scripts/cps.py base $M --chunks 2 --suffix=-n2
[ -f $D/base-wiki-c1024-n8.kld ] || $PY scripts/cps.py base $M --chunks 8 --suffix=-n8
# the BF16 GGUF is regenerable from the HF snapshot (cps.py convert); free its space once references and arms exist
/bin/rm -f $D/bf16.gguf

# instrument tests: factor 1 reproduces stock (Metal form), full capacity, exact replay
[ -f results/tests/$M-q4_k.json ] || $PY scripts/run_tests.py $M q4_k --only 2 3
CAP=$($PY -c "import sys; sys.path.insert(0, 'scripts'); import cps; print(cps.slots('$M', 'q4_k', 0.25))")
$PY scripts/run_replay.py $M q4_k --chunks-suffix=-n2 --configs 1:2:${CAP}:lfu ${RB}:${CAP}:lfu inf:1:${CAP}:lfu

$PY scripts/cps.py grid $M --tag oos-$M-wiki --types q6_k q4_k iq3_s iq2_s iq2_xs --fracs $FRACS --policies $POL
$PY scripts/cps.py topk $M --tag oos-$M-wiki-topk --types q4_k iq3_s --fracs $FRACS
echo "pipeline done: $M"
