import numpy as np
import torch
from torch import nn
from .neural import Neural
from .base import flat


class LSTMAE(Neural):
    length = 5

    def __init__(self, features, **kwargs):
        super().__init__(**kwargs)
        self.encoder = nn.LSTM(features, 64, batch_first=True)
        self.decoder = nn.LSTM(64, 64, batch_first=True)
        self.out = nn.Linear(64, features)

    def samples(self, X):
        return self.tensor(flat(X)).unfold(0, self.length, 1).transpose(1, 2)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        seq, _ = self.decoder(h.transpose(0, 1).expand(-1, self.length, -1).contiguous())
        return (self.out(seq) - x).square().mean(-1)

    def objective(self, batch):
        return self(batch).mean()

    @torch.no_grad()
    def score(self, X):
        last = torch.cat([self(b)[:, -1] for b in self.samples(X).split(64)])
        return np.r_[np.zeros(self.length - 1), last.cpu().numpy()]
