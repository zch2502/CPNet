# CPNet: A Lightweight Cycle-Aware Model for Forecasting Cycle Peaks in Time Series

Official implementation of **CPNet**, a lightweight cycle-aware network for *cycle peak
forecasting* (CPF): instead of minimising the average error over the whole horizon, CPNet
predicts the maximum value inside every future cycle.

CPNet is built from three sequential modules, and each of them has a direct counterpart in
this repository:

| Paper | Module | Where |
| --- | --- | --- |
| Section 4.2 | **ACF-based cycle detection**: infers the dominant period `T` from the training split | `utils/cycle_detection.py` |
| Section 4.3 | **Residual Cycle Forecasting backbone**: learnable cyclic template + shallow linear/MLP head | `models/CPNet.py` |
| Section 4.4 | **Peak-Aware Module**: parameter-free Seq2Peak decoder + peak-aware hybrid loss | `layers/Seq2Peak.py`, `exp/exp_main.py` |

The cycle length is *detected*, not hand-set: when `--cycle` is left at its default `0`, the
ACF module runs on the training split before the backbone is instantiated, and the resulting
`T` is used both by the learnable cyclic template and by the Seq2Peak decoder. Passing an
explicit `--cycle N` overrides the detector (useful when reproducing a stored number).

## Repository structure

```
CPNet/
├── run.py                        # command line entry point
├── data_provider/
│   ├── data_factory.py           # build_dataset / data_provider
│   └── data_loader.py            # ETT, custom, Solar and PEMS datasets
├── exp/
│   ├── exp_basic.py              # device / model construction
│   └── exp_main.py               # training, evaluation, peak-aware hybrid loss
├── layers/
│   ├── Seq2Peak.py               # parameter-free sequence-to-peak decoder
│   └── ...                       # backbones of the baseline models
├── models/
│   ├── CPNet.py                  # CPNet (RCF backbone + peak-aware module)
│   └── ...                       # baselines (DLinear, iTransformer, PatchTST, CycleNet, ...)
├── utils/
│   ├── cycle_detection.py        # ACF cycle detector (module 1 of CPNet)
│   ├── metrics.py, tools.py, timefeatures.py, masking.py
├── scripts/
│   ├── CPNet/Input-96-mlp/       # CPNet main results + baseline peak scripts
│   ├── CycleNet/                 # baseline reproduction scripts
│   ├── measure/                  # parameters, MACs, latency, memory
│   └── detect_cycle.py           # prints detected T for all benchmarks
└── requirements.txt
```

## Environment

Python 3.8+ and PyTorch. Install the dependencies with

```bash
pip install -r requirements.txt
```

Everything was developed and tested with PyTorch 2.x on a single NVIDIA GPU. CPU execution
works as well (`--use_gpu False`).

## Data

Datasets are **not** shipped with the repository. Download them and place every `csv` file in
`./dataset/`:

```
dataset/
├── ETTh1.csv  ETTh2.csv  ETTm1.csv  ETTm2.csv
├── weather.csv  electricity.csv  traffic.csv
└── PEMS03.npz  PEMS04.npz  PEMS07.npz  PEMS08.npz     # optional
```

* ETT variants: <https://github.com/zhouhaoyi/ETDataset>
* Weather, Electricity, Traffic: the standard long-term forecasting splits, e.g.
  <https://github.com/thuml/Time-Series-Library/tree/main/dataset>

`dataset/` is listed in `.gitignore`, so the data never enters version control. The loaders
split each file chronologically (6:2:2 for the custom datasets, 12/4/4 months for ETT), and
standardisation statistics are fitted on the training split only.

## Training and main results

The CPNet main results (7 datasets x 4 horizons x 3 seeds x 2 configurations) are reproduced by

```bash
bash scripts/CPNet/Input-96-mlp/main_results.sh
```

Each run takes `seq_len=96`, `label_len=0`, MLP backbone, `train_epochs=30`, `patience=5`,
`learning_rate=0.01`, OneCycleLR, and the peak-aware hybrid loss with `--loss huber`.
The two configurations differ only in `alpha`:

| Configuration | alpha | Meaning |
| --- | --- | --- |
| CPNet-S | 1.0 | sequence-level forecaster with the Huber base loss (peak term disabled) |
| CPNet-P | 0.4 | full model: `0.4 * L_seq + 0.6 * L_peak`, `delta = 0.1` |

A single experiment can be started directly:

```bash
python -u run.py \
  --is_training 1 --model CPNet --data ETTh1 \
  --root_path ./dataset/ --data_path ETTh1.csv \
  --features M --seq_len 96 --pred_len 96 --enc_in 7 \
  --model_id ETTh1_96_96_CPNet_mlp_alpha0.4 \
  --model_type mlp --alpha 0.4 --loss huber --huber_delta 0.1 \
  --train_epochs 30 --patience 5 \
  --batch_size 256 --learning_rate 0.01 --random_seed 2024
```

## Cycle length detection (Table 1)

`scripts/detect_cycle.py` applies the ACF detector to the training split of every benchmark
and prints the detected period next to the value used in the paper:

```bash
python -u scripts/detect_cycle.py
```

```
dataset       steps     channels    config T  ACF T     match
------------------------------------------------------------------
ETTh1         8640      7           24        24        yes
...
```

The expected periods are `24` (ETTh1, ETTh2), `96` (ETTm1, ETTm2), `144` (Weather) and `168`
(Electricity, Traffic). The detector evaluates lags `1..500` on the channel-averaged
autocorrelation, keeps local maxima above `0.05`, and snaps the winner to the nearest multiple
of 24 (`--acf_max_lag`, `--acf_threshold`, `--acf_min_cycle`, `--acf_snap_base`).

Because the detector needs the raw training series, it is executed inside the experiment
pipeline (`Exp_Main._build_model`) rather than inside the network module, and it prints one
line per run:

```
[CycleDetector] ACF on the training split: 8640 steps x 7 channels -> T=24
```

## Baselines

Comparison models are registered in `exp/exp_main.py` (`DLinear`, `Linear`, `NLinear`,
`PatchTST`, `iTransformer`, `Autoformer`, `Informer`, `Transformer`, `SegRNN`, `SparseTSF`,
`RLinear`, `RMLP`, `LDLinear`, `CycleNet`, `TQNet`, `CycleiTransformer`).

* `scripts/CycleNet/` holds the baseline reproduction scripts (Linear / MLP backbones,
  several input lengths, PEMS and the standard-decomposition scripts).
* `scripts/CPNet/Input-96-mlp/cyclenet_peak.sh` and `tqnet_peak.sh` evaluate the two
  cycle-aware baselines with the same peak metrics as CPNet (`alpha=1.0`, `--loss mse`,
  i.e. the original behaviour of those models). They pass `--cycle` explicitly to stay
  bit-compatible with the reported numbers.

Every model is evaluated with the same code path, so sequence and peak metrics are always
computed identically: the Seq2Peak decoder is applied to the prediction and to the ground
truth, and MSE/MAE are reported for both.

## Efficiency measurement

```bash
bash scripts/measure/measure.sh
# or a single model
python -u scripts/measure/measure.py --model CPNet --model_type mlp
```

Reports parameter count, MACs, inference latency (batch = 1, averaged over 100 runs) and peak
training memory, using a real ETTh1 batch. Requires `thop` and `psutil`.

## Outputs

* `./checkpoints/<model_id>/checkpoint.pth` - best validation checkpoint (loaded back
  automatically after training).
* `./results/result.txt` - one block per run:
  ```
  time: 2026-01-01 12:00:00
  ETTh1_96_96_CPNet_mlp_alpha0.4
  cycle:24
  alpha:0.4, mse:..., mae:...
  peak_mse:..., peak_mae:...
  ```
* `--save_arrays` additionally dumps `pred.npy`, `true.npy`, `x.npy`, `peak_pred.npy`,
  `peak_true.npy` and `metrics.npy` under `./results/<model_id>/`.
* `--save_visual` dumps a PDF/TXT preview every 5 test batches under
  `./results/visual/<model_id>/` (off by default, so a normal run only writes the metrics).

Both `checkpoints/` and `results/` are git-ignored.

## Citation

```bibtex
@article{cpnet,
  title   = {CPNet: A lightweight cycle-aware model for forecasting cycle peaks in time series},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE). Parts of `data_provider/`,
`layers/` and `utils/` follow the public code of CycleNet, Autoformer and the Time-Series
Library, and keep their original licences.
