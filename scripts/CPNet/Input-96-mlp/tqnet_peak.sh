#!/bin/bash

# ============================================================
# TQNet baseline - peak metrics
# alpha=1.0, loss=mse (the original TQNet behaviour, no peak optimisation)
# 7 datasets x 4 pred_lens x 1 seed
# writes MSE, MAE, Peak MSE, Peak MAE to results/result.txt
# ============================================================

echo "===== ETTh1 TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed 2026
done

echo "===== ETTh2 TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTh2.csv \
      --model_id ETTh2_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data ETTh2 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed 2026
done

echo "===== ETTm1 TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTm1.csv \
      --model_id ETTm1_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data ETTm1 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 96 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed 2026
done

echo "===== ETTm2 TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTm2.csv \
      --model_id ETTm2_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data ETTm2 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 96 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed 2026
done

echo "===== Weather TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path weather.csv \
      --model_id weather_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 21 \
      --cycle 144 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed 2026
done

echo "===== Electricity TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path electricity.csv \
      --model_id Electricity_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 321 \
      --cycle 168 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --itr 1 --batch_size 64 --learning_rate 0.01 --random_seed 2026
done

echo "===== Traffic TQNet ====="
for pred_len in 96 192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path traffic.csv \
      --model_id traffic_96_${pred_len}_TQNet_baseline_seed2026 \
      --model TQNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 862 \
      --cycle 168 \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --itr 1 --batch_size 16 --learning_rate 0.01 --random_seed 2026
done

echo "===== TQNet Baseline Done. Results in result.txt ====="