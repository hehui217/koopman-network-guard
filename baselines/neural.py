import torch
from torch import nn
from .base import Detector


class Neural(Detector, nn.Module):
    def __init__(self, device, epochs):
        super().__init__()
        self.device, self.epochs = device, epochs

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def samples(self, X):
        return self.tensor(X)

    def fit(self, X):
        self.to(self.device).train()
        samples = self.samples(X)
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        for _ in range(self.epochs):
            for batch in samples.split(32):
                optimizer.zero_grad(set_to_none=True)
                loss = self.objective(batch)
                loss.backward()
                optimizer.step()
        self.eval()
        return self


class SpatialAttentionAE(Neural):
    """Attention-pool node embeddings to a single reconstruction bottleneck."""
    def __init__(self, n, f, **kwargs):
        super().__init__(**kwargs)
        self.embed = nn.Sequential(nn.Linear(f, 32), nn.Tanh())
        self.logit = nn.Linear(32, 1, bias=False)
        self.decoder = nn.Linear(32, n * f)

    def forward(self, x):
        h = self.embed(x)
        a = self.logit(h).softmax(dim=1)
        y = self.decoder((a * h).sum(dim=1)).reshape_as(x)
        return (y - x).square().mean((1, 2)), a.squeeze(-1)

    def objective(self, batch):
        return self(batch)[0].mean()

    @torch.no_grad()
    def score(self, X):
        return self(self.tensor(X))[0].cpu().numpy()

    @torch.no_grad()
    def weights(self, X):
        return self(self.tensor(X))[1].cpu().numpy()
