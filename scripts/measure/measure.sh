#!/bin/bash
# ================================================================
# Efficiency measurement for every supported model.
# Reports parameters, MACs, inference latency and peak training memory
# (enc_in=7, seq_len=96, pred_len=96, ETTh1).
#
# Requires thop and psutil. The cycle length of cycle-aware models is
# detected by the ACF module, so no --cycle argument is needed.
#
# Usage (from anywhere):  bash scripts/measure/measure.sh
# ================================================================

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

run () {
    echo ""
    echo ">>> $*"
    python -u scripts/measure/measure.py "$@"
}

echo "================================================================"
echo "Efficiency measurement (enc_in=7, seq_len=96, pred_len=96)"
echo "================================================================"

# models without a cyclic template
run --model DLinear --enc_in 7
run --model PatchTST --enc_in 7
run --model iTransformer --enc_in 7

# models with a learnable cyclic template
run --model TQNet --enc_in 7
run --model CycleNet --enc_in 7
run --model CPNet --enc_in 7 --model_type mlp

echo ""
echo "================================================================"
echo "done"
echo "================================================================"
