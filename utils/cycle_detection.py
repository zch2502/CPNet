"""
ACF-based cycle length detection: the first module of CPNet (Section 4.2).

Pipeline, following Eq. (4)-(6) of the paper:

1. per-channel normalised autocorrelation function (ACF) for lags 1..max_lag
2. channel average, which reinforces the shared periodic component and
   suppresses channel specific noise (Eq. (5))
3. the lag with the largest ACF among local maxima that exceed `threshold`
   is taken as the raw estimate, which avoids the shorter lags that usually
   correspond to divisors of the true period
4. the raw estimate is snapped to the nearest integer multiple of `snap_base`
   (Eq. (6)), reflecting that engineering systems operate on natural days

The detector is applied to the training split only, so the test horizon never
influences the selected period. `resolve_cycle_length` is the entry point used
by the experiment pipeline.
"""

import numpy as np


def compute_acf(x, max_lag):
    """Normalised autocorrelation of a 1-D sequence for lags 1..max_lag."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    x = x - np.mean(x)
    var = np.sum(x ** 2)
    if var <= 0:
        return np.zeros(max_lag)
    acf = np.empty(max_lag, dtype=np.float64)
    for k in range(1, max_lag + 1):
        acf[k - 1] = np.sum(x[:n - k] * x[k:]) / var
    return acf


def snap_to_multiple(detected, base=24, max_lag=500, min_cycle=10):
    """Snap a detected period to the nearest integer multiple of `base`."""
    lower = (detected // base) * base
    upper = lower + base
    if upper > max_lag:
        snapped = lower
    elif abs(detected - lower) <= abs(detected - upper):
        snapped = lower
    else:
        snapped = upper
    return snapped if snapped >= min_cycle else detected


def detect_cycle_length(data, max_lag=500, min_cycle=10, threshold=0.05, snap_base=24):
    """Detect the dominant cycle length of a (n_steps, n_channels) array.

    Args:
        data: time series of shape (n_steps, n_channels). A 1-D array is treated
            as a single channel.
        max_lag: largest lag K evaluated by the ACF.
        min_cycle: smallest lag considered as a cycle candidate.
        threshold: a local maximum must exceed this ACF value to be a candidate.
        snap_base: the estimate is snapped to a multiple of this value.

    Returns:
        The detected cycle length T as an int.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]

    n_steps = data.shape[0]
    max_lag = int(min(max_lag, max(2, n_steps - 2)))

    acf_mean = np.zeros(max_lag, dtype=np.float64)
    for c in range(data.shape[1]):
        acf_mean += compute_acf(data[:, c], max_lag)
    acf_mean /= data.shape[1]

    # index i of acf_mean corresponds to lag i + 1
    peaks = []
    for lag in range(min_cycle, max_lag - 1):
        if (acf_mean[lag] > acf_mean[lag - 1]
                and acf_mean[lag] > acf_mean[lag + 1]
                and acf_mean[lag] > threshold):
            peaks.append((lag + 1, acf_mean[lag]))

    if not peaks:
        # no candidate above the threshold: fall back to the daily period
        return int(snap_base)

    peaks.sort(key=lambda item: item[1], reverse=True)
    raw = peaks[0][0]
    return int(snap_to_multiple(raw, base=snap_base, max_lag=max_lag, min_cycle=min_cycle))


class ACFCycleDetector(object):
    """Module 1 of CPNet: infers the dominant period T from a training series."""

    def __init__(self, max_lag=500, min_cycle=10, threshold=0.05, snap_base=24):
        self.max_lag = max_lag
        self.min_cycle = min_cycle
        self.threshold = threshold
        self.snap_base = snap_base

    def detect(self, data):
        return detect_cycle_length(
            data,
            max_lag=self.max_lag,
            min_cycle=self.min_cycle,
            threshold=self.threshold,
            snap_base=self.snap_base,
        )

    @classmethod
    def from_args(cls, args):
        return cls(
            max_lag=getattr(args, 'acf_max_lag', 500),
            min_cycle=getattr(args, 'acf_min_cycle', 10),
            threshold=getattr(args, 'acf_threshold', 0.05),
            snap_base=getattr(args, 'acf_snap_base', 24),
        )


def load_train_series(args):
    """Load the training split of `args` and return it as a (n_steps, n_ch) array."""
    # imported here to keep this module free of a circular import at package load
    from data_provider.data_factory import build_dataset

    train_set = build_dataset(args, flag='train')
    return np.asarray(train_set.data_x)


def resolve_cycle_length(args, verbose=True):
    """Return the cycle length T used by this run.

    A positive `args.cycle` is treated as an explicit override; when it is 0 the
    ACF detector is applied to the training split, as described in Section 4.2.
    """
    cycle = int(getattr(args, 'cycle', 0) or 0)
    if cycle > 0:
        if verbose:
            print('[CycleDetector] cycle length T={} (user specified)'.format(cycle))
        return cycle

    data = load_train_series(args)
    detector = ACFCycleDetector.from_args(args)
    cycle = detector.detect(data)
    if verbose:
        print('[CycleDetector] ACF on the training split: {} steps x {} channels -> T={}'.format(
            data.shape[0], data.shape[1], cycle))
    return cycle
