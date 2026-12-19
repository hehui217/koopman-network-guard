"""Normal-prefix fitting; calibration and chronological evaluation live outside."""
import numpy as np
import torch
from .iforest import IForest
from .ocsvm import OCSVM
from .lstm_ae import LSTMAE
from .gnn_ae import GraphAE, LatentDMD
from .dmd import DMD
from .neural import SpatialAttentionAE


def fit_all(X, adj, nfit, device, seed, epochs):
    X = np.asarray(X, dtype=np.float32)
    adj = np.asarray(adj, dtype=np.float32)
    t, n, f = X.shape
    if n == 0 or f == 0 or adj.shape != (n, n) or not 5 <= nfit < t or epochs < 1:
        raise ValueError('Invalid input shape, training length or epoch count')
    if not np.isfinite(X).all() or not np.isfinite(adj).all():
        raise ValueError('Nonfinite input')
    train = X[:nfit]
    opts = dict(device=device, epochs=epochs)
    counts, scores = {}, {}

    def fit(name, factory):
        # Reset before initialization so graph ablations start from matched weights.
        torch.manual_seed(seed)
        model = factory().fit(train)
        if isinstance(model, torch.nn.Module):
            counts[name] = sum(p.numel() for p in model.parameters())
        return model

    full = fit('full', lambda: GraphAE(adj, f, **opts))
    dmd = DMD().fit(train)
    models = {
        'full': full,
        'iforest': IForest(seed).fit(train),
        'ocsvm': OCSVM().fit(train),
        'lstm_ae': fit('lstm_ae', lambda: LSTMAE(n*f, **opts)),
        'gnn_ae': fit('gnn_ae', lambda: GraphAE(adj, f, dynamics=False, **opts)),
        'dmd': dmd,
        'no_graph': fit('no_graph', lambda: GraphAE(np.eye(n), f, **opts)),
        'latent_dmd': LatentDMD(full).fit(train),
    }
    att = fit('attention', lambda: SpatialAttentionAE(n, f, **opts))
    for name, model in models.items():
        scores[name] = model.score(X)
    z, _, gradient, K = full.explain(X)
    attention = att.weights(X)
    if not all(np.isfinite(v).all() for v in [*scores.values(), z, K, gradient, attention]):
        raise FloatingPointError('Nonfinite model output')
    info = dict(epochs=int(epochs), device=str(full.K.weight.device), seed=int(seed),
                torch_version=str(torch.__version__), parameters=counts, optimizer='Adam',
                lr=0.001, batch_size=32, hidden=32, latent=16, lambda_koopman=0.5,
                lstm_hidden=64, seq_len=5, iforest_trees=100, ocsvm_nu=0.05,
                ocsvm_gamma='scale', dmd_rank=dmd.rank, nfit=int(nfit))
    if full.K.weight.is_cuda:
        info['gpu'] = torch.cuda.get_device_name(full.K.weight.device)
    return dict(scores=scores, z=z, K=K, gradient=gradient, attention=attention, info=info)
