"""
Seq2Peak decoder: the parameter-free sequence-to-peak transformation of CPNet
(Section 4.4.1).

The prediction horizon is partitioned into consecutive, non-overlapping segments
of length T and the maximum of each segment is returned. When the horizon is not
divisible by T, the last segment takes the maximum over the remaining steps.
"""

import torch
import torch.nn as nn


def seq2peak(y, cycle_len):
    """Extract cycle-level maxima from a sequence prediction.

    Args:
        y: tensor of shape (batch, length, channels).
        cycle_len: cycle length T.

    Returns:
        Tensor of shape (batch, ceil(length / T), channels) holding the maximum
        of every segment.
    """
    if y.dim() != 3:
        raise ValueError('seq2peak expects a (batch, length, channels) tensor, got shape {}'.format(tuple(y.shape)))
    cycle_len = int(cycle_len)
    if cycle_len <= 0:
        raise ValueError('cycle_len must be positive, got {}'.format(cycle_len))

    length = y.shape[1]
    if cycle_len >= length:
        return y.max(dim=1, keepdim=True).values

    pad = (-length) % cycle_len
    if pad:
        # pad the tail with -inf so that the incomplete last segment keeps only
        # its real time steps inside the window
        filler = torch.full_like(y[:, :1, :], float('-inf')).expand(y.shape[0], pad, y.shape[2])
        y = torch.cat([y, filler], dim=1)

    y = y.view(y.shape[0], -1, cycle_len, y.shape[2])
    return y.amax(dim=2)


class Seq2Peak(nn.Module):
    """Parameter-free module wrapper of :func:`seq2peak`."""

    def __init__(self, cycle_len):
        super(Seq2Peak, self).__init__()
        self.cycle_len = int(cycle_len)

    def forward(self, y):
        return seq2peak(y, self.cycle_len)

    def extra_repr(self):
        return 'cycle_len={}'.format(self.cycle_len)
