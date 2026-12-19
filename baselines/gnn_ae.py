import numpy as np
import torch
from torch import nn
from .neural import Neural


class GraphAE(Neural):
    def __init__(self, adj, features, dynamics=True, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer('adj', self.tensor(adj))
        self.local = nn.Linear(features, 32)
        self.message = nn.Linear(32, 16)
        self.decoder = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, features))
        self.K = nn.Linear(16, 16, bias=False) if dynamics else None

    def forward(self, x):
        h = self.local(x).relu()
        z = self.message((h + self.adj @ h) / 2)
        return z, (self.decoder(z) - x).square().mean((1, 2))

    def samples(self, X):
        x = self.tensor(X)
        return torch.stack((x[:-1], x[1:]), dim=1)

    def objective(self, batch):
        z, rec = self(batch.flatten(0, 1))
        if self.K is None:
            return rec.mean()
        return rec.mean() + 0.5 * (z[1::2] - self.K(z[::2])).square().mean()

    @torch.no_grad()
    def score(self, X):
        z, rec = self(self.tensor(X))
        if self.K is not None:
            rec[1:] += 0.5 * (z[1:] - self.K(z[:-1])).square().mean((1, 2))
        return rec.cpu().numpy()

    def explain(self, X):
        x = self.tensor(X).detach().requires_grad_(True)
        z, rec = self(x)
        grad, = torch.autograd.grad(rec.sum(), x)
        return (z.detach().cpu().numpy(), rec.detach().cpu().numpy(),
                grad.norm(dim=2).detach().cpu().numpy(), self.K.weight.detach().cpu().numpy())


class LatentDMD(Neural):
    """Replace only K, keeping the full model's fitted encoder/decoder frozen."""
    def __init__(self, trained):
        super().__init__(trained.device, 0)
        self.trained = trained

    @torch.no_grad()
    def fit(self, X):
        z = self.trained(self.tensor(X))[0].cpu().numpy().astype(np.float64)
        a = z[:-1].reshape(-1, z.shape[-1])
        b = z[1:].reshape(-1, z.shape[-1])
        self.coef = self.tensor(np.linalg.lstsq(a, b, rcond=1e-8)[0])
        return self

    @torch.no_grad()
    def score(self, X):
        z, rec = self.trained(self.tensor(X))
        rec[1:] += 0.5 * (z[1:] - z[:-1] @ self.coef).square().mean((1, 2))
        return rec.cpu().numpy()
