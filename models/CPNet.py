"""
CPNet: a lightweight cycle-aware network for cycle peak forecasting.

The network implements the three sequential modules of Section 4:

1. ACF-based cycle detection (``utils/cycle_detection.py``). It runs before this
   module is instantiated and writes the detected period into ``configs.cycle``,
   which is the prior used by both modules below.
2. Residual Cycle Forecasting (RCF) backbone (Section 4.3): a learnable cyclic
   template (``RecurrentCycle``) supplies the cyclic component of the input and
   of the horizon; the residual is mapped by a shallow linear / MLP head and the
   cyclic component is added back. All channels share one set of parameters
   (channel independence).
3. Peak-Aware Module (Section 4.4): the parameter-free ``Seq2Peak`` decoder turns
   the sequence prediction into cycle-level maxima. The matching hybrid loss is
   applied by the training loop in ``exp/exp_main.py``.

``forward`` returns ``(sequence prediction, cycle peak prediction)``.
"""

import torch
import torch.nn as nn

from layers.Seq2Peak import Seq2Peak


class RecurrentCycle(nn.Module):
    """Learnable cyclic template, aligned to the phase index of each sample."""

    def __init__(self, cycle_len, channel_size):
        super(RecurrentCycle, self).__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        # index: (batch,) phase of the first time step, length: number of steps
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len
        return self.data[gather_index]


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin

        # learnable cyclic template, initialised to zeros
        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)

        assert self.model_type in ['linear', 'mlp']
        if self.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        elif self.model_type == 'mlp':
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len)
            )

        # parameter-free sequence-to-peak decoder
        self.seq2peak = Seq2Peak(self.cycle_len)

    def forward(self, x, cycle_index):
        # x: (batch, seq_len, enc_in), cycle_index: (batch,)
        batch_size, _, _ = x.shape

        # instance normalisation
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        # remove the cyclic component of the input window
        x = x - self.cycleQueue(cycle_index, self.seq_len)

        # forecast the residual with a shared, channel independent head
        y = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)

        # add the cyclic component of the horizon back
        y = y + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)

        # instance de-normalisation
        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean

        # peak-aware module: cycle-level maxima of the sequence prediction
        y_peak = self.seq2peak(y)

        return y, y_peak
