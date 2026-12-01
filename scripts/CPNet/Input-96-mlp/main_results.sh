#!/bin/bash

# ============================================================
# CPNet main results - MLP backbone
# 7 datasets x 4 pred_len x 3 seeds x 2 configurations
#   CPNet-S: alpha = 1.0  (sequence-level forecaster with Huber loss)
#   CPNet-P: alpha = 0.4  (full peak-aware model, paper setting)
#
# The cycle length T is NOT passed on purpose: module 1 of CPNet detects it
# with the ACF detector on the training split (Section 4.2 of the paper).
# Each run prints a line such as
#     [CycleDetector] ACF on the training split: 8640 steps x 7 channels -> T=24
#
# Run from the repository root:  bash scripts/CPNet/Input-96-mlp/main_results.sh
# ============================================================

run_dataset () {
    data=$1          # --data value
    data_path=$2     # csv file name without extension
    enc_in=$3        # number of channels
    batch_size=$4    # batch size
    tag=$5           # dataset tag used in model_id

    for pred_len in 96 192 336 720
    do
    for random_seed in 2024 2025 2026
    do
    for alpha in 1.0 0.4
    do
        python -u run.py \
          --is_training 1 \
          --root_path ./dataset/ \
          --data_path ${data_path}.csv \
          --model_id ${tag}_96_${pred_len}_CPNet_mlp_alpha${alpha}_delta0.1_seed${random_seed} \
          --model CPNet \
          --data ${data} \
          --features M \
          --seq_len 96 \
          --pred_len ${pred_len} \
          --enc_in ${enc_in} \
          --model_type mlp \
          --train_epochs 30 \
          --patience 5 \
          --alpha ${alpha} \
          --loss huber \
          --huber_delta 0.1 \
          --itr 1 --batch_size ${batch_size} --learning_rate 0.01 --random_seed ${random_seed}
    done
    done
    done
}

echo "===== ETTh1 MLP ====="
run_dataset ETTh1 ETTh1 7 256 ETTh1

echo "===== ETTh2 MLP ====="
run_dataset ETTh2 ETTh2 7 256 ETTh2

echo "===== ETTm1 MLP ====="
run_dataset ETTm1 ETTm1 7 256 ETTm1

echo "===== ETTm2 MLP ====="
run_dataset ETTm2 ETTm2 7 256 ETTm2

echo "===== Weather MLP ====="
run_dataset custom weather 21 256 weather

echo "===== Electricity MLP ====="
run_dataset custom electricity 321 64 Electricity

echo "===== Traffic MLP ====="
run_dataset custom traffic 862 64 traffic

echo "===== CPNet MLP main results done. Metrics are appended to results/result.txt ====="
