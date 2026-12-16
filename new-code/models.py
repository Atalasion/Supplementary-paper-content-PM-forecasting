"""Networks of Section 2.2 and the baselines of Section 3.6."""
import torch
from torch import nn

from data_pipeline import GROUP_SIZE, N_STATIONS, WINDOW

FILTERS = 64
HIDDEN = FILTERS * N_STATIONS   # 512
MET_FEATURES = 4


class ForecastNet(nn.Module):
    """Optional 3D convolution -> two recurrent layers, fused with meteorology.

    pm:  (batch, stations, group, 72), target station first in each group
    met: (batch, 72, 4)
    returns (batch, stations), the scaled PM2.5 at t + H

    plain=True drops batch normalization and He-normal initialization.
    """

    def __init__(self, recurrent=nn.GRU, convolution=True, group_size=GROUP_SIZE, plain=False):
        super().__init__()
        self.group_size = group_size
        self.conv = nn.Conv3d(1, FILTERS, (1, group_size, 1)) if convolution else None
        self.recurrent = recurrent(HIDDEN if convolution else N_STATIONS, HIDDEN,
                                   num_layers=2, batch_first=True, dropout=0.02)
        self.project = nn.Linear(HIDDEN, 250)
        self.met = nn.Linear(WINDOW * MET_FEATURES, 100)
        self.norm = nn.Identity() if plain else nn.BatchNorm1d(350)
        self.fuse = nn.Linear(350, 100)
        self.output = nn.Linear(100, N_STATIONS)
        self.activation = nn.SELU()
        if not plain:
            self._initialize()

    def _initialize(self):
        """He-normal weights and zero biases; batch normalization keeps its defaults."""
        for name, parameter in self.named_parameters():
            if name.startswith("norm"):
                continue
            if parameter.dim() > 1:
                nn.init.kaiming_normal_(parameter, nonlinearity="relu")
            else:
                nn.init.zeros_(parameter)

    def forward(self, pm, met):
        pm = pm[:, :, :self.group_size]
        if self.conv is None:
            sequence = pm[:, :, 0].transpose(1, 2)                        # (B, 72, 8)
        else:
            features = self.activation(self.conv(pm.unsqueeze(1)))        # (B, 64, 8, 1, 72)
            sequence = features.permute(0, 4, 1, 2, 3).flatten(2)         # (B, 72, 512)
        hidden = self.recurrent(sequence)[0][:, -1]
        fused = torch.cat((self.project(hidden), self.activation(self.met(met.flatten(1)))), dim=1)
        return self.output(self.activation(self.fuse(self.norm(fused))))


MODELS = {
    "Proposed": lambda: ForecastNet(),
    "Proposed-plain": lambda: ForecastNet(plain=True),
    "LSTM": lambda: ForecastNet(nn.LSTM, convolution=False, group_size=1),
    "GRU": lambda: ForecastNet(nn.GRU, convolution=False, group_size=1),
    "CNN-LSTM": lambda: ForecastNet(nn.LSTM, group_size=1),
    "CNN-GRU": lambda: ForecastNet(nn.GRU, group_size=1),
}
