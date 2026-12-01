model_name=CycleNet

root_path_name=./dataset/
data_path_name=ETTm1.csv
model_id_name=ETTm1
data_name=ETTm1

model_type='linear'
seq_len=96
for pred_len in 96 192 336 720
do
# for random_seed in 2024 2025 2026 2027 2028
for random_seed in 2026
do
for delta in 0.5 # the optimal delta is expected between 0.1 and 0.5 and also depends on pred_len
do
for alpha in 0.5 0.7 0.9 0.99
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len'_'alpha${alpha}'_'huber${delta} \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 96 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 5 \
      --alpha $alpha \
      --loss huber \
      --huber_delta $delta \
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done
done
done

