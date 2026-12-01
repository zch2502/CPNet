"""
Print the cycle length T that the ACF detector extracts for every benchmark.

This is the script behind Table 1 of the paper: it applies module 1 of CPNet
(Section 4.2) to the training split of each dataset and reports the detected
period next to the value used by the experiment scripts.

Usage (from the repository root, with ./dataset/ populated):
    python -u scripts/detect_cycle.py
"""

import argparse
import os
import sys
from types import SimpleNamespace

# make the repository root importable when the script is executed from scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cycle_detection import ACFCycleDetector  # noqa: E402
from data_provider.data_factory import build_dataset  # noqa: E402

# name, --data value, csv file, channels, sampling frequency, T used in the paper
DATASETS = [
    ('ETTh1', 'ETTh1', 'ETTh1.csv', 7, 'h', 24),
    ('ETTh2', 'ETTh2', 'ETTh2.csv', 7, 'h', 24),
    ('ETTm1', 'ETTm1', 'ETTm1.csv', 7, 't', 96),
    ('ETTm2', 'ETTm2', 'ETTm2.csv', 7, 't', 96),
    ('Weather', 'custom', 'weather.csv', 21, 't', 144),
    ('Electricity', 'custom', 'electricity.csv', 321, 'h', 168),
    ('Traffic', 'custom', 'traffic.csv', 862, 'h', 168),
]


def dataset_args(data, data_path, freq, root_path):
    """Minimal config object understood by data_provider.build_dataset."""
    return SimpleNamespace(
        data=data,
        data_path=data_path,
        root_path=root_path,
        features='M',
        target='OT',
        seq_len=96,
        label_len=0,
        pred_len=96,
        embed='fixed',   # time features are irrelevant for cycle detection
        freq=freq,
        cycle=0,
    )


def main():
    parser = argparse.ArgumentParser(description='ACF-based cycle length detection for all benchmarks')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='folder holding the csv files')
    parser.add_argument('--acf_max_lag', type=int, default=500, help='largest lag searched by the ACF')
    parser.add_argument('--acf_threshold', type=float, default=0.05, help='minimum ACF value of a candidate peak')
    parser.add_argument('--acf_min_cycle', type=int, default=10, help='smallest lag considered')
    parser.add_argument('--acf_snap_base', type=int, default=24, help='snap the estimate to a multiple of this value')
    args = parser.parse_args()

    detector = ACFCycleDetector(
        max_lag=args.acf_max_lag,
        min_cycle=args.acf_min_cycle,
        threshold=args.acf_threshold,
        snap_base=args.acf_snap_base,
    )

    print('{:<14}{:<8}{:<12}{:<10}{:<10}{}'.format(
        'dataset', 'steps', 'channels', 'config T', 'ACF T', 'match'))
    print('-' * 66)

    for name, data, data_path, channels, freq, expected in DATASETS:
        csv_path = os.path.join(args.root_path, data_path)
        if not os.path.exists(csv_path):
            print('{:<14}{}'.format(name, 'skipped, {} not found'.format(csv_path)))
            continue

        data_set = build_dataset(dataset_args(data, data_path, freq, args.root_path), flag='train')
        series = data_set.data_x
        detected = detector.detect(series)
        print('{:<14}{:<8}{:<12}{:<10}{:<10}{}'.format(
            name, series.shape[0], series.shape[1], expected, detected,
            'yes' if detected == expected else 'NO'))


if __name__ == '__main__':
    main()
