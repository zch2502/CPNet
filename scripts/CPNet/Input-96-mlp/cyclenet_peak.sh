#!/bin/bash

# ============================================================
# CycleNet baseline - peak metrics
# alpha=1.0, loss=mse (the original CycleNet behaviour)
# 7 datasets x 4 pred_lens x 3 seeds
# writes MSE, MAE, Peak MSE, Peak MAE to results/result.txt
# ============================================================

echo "===== ETTh1 CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== ETTh2 CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTh2.csv \
      --model_id ETTh2_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data ETTh2 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== ETTm1 CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTm1.csv \
      --model_id ETTm1_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data ETTm1 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 96 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== ETTm2 CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path ETTm2.csv \
      --model_id ETTm2_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data ETTm2 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 96 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== Weather CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path weather.csv \
      --model_id weather_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 21 \
      --cycle 144 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== Electricity CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path electricity.csv \
      --model_id Electricity_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 321 \
      --cycle 168 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 64 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== Traffic CycleNet ====="
for pred_len in 96 192 336 720
do
for random_seed in 2024 2025 2026
do
    python -u run.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path traffic.csv \
      --model_id traffic_96_${pred_len}_CycleNet_baseline_seed${random_seed} \
      --model CycleNet \
      --data custom \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --enc_in 862 \
      --cycle 168 \
      --model_type mlp \
      --train_epochs 30 \
      --patience 5 \
      --alpha 1.0 \
      --loss mse \
      --huber_delta 0.5 \
      --itr 1 --batch_size 64 --learning_rate 0.01 --random_seed $random_seed
done
done

echo "===== CycleNet Baseline Done. Results in result.txt ====="
