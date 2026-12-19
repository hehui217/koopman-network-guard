"""Causal rolling spectra. Split the input at time gaps before scoring."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def drift_series(z, K, nfit, width=5):
    """Mean matched spectral displacement from a training-only reference.

    K acts on columns. Training scores are in-sample diagnostics, not alerts.
    """
    z = np.asarray(z, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if z.ndim != 3 or min(z.shape) == 0 or K.shape != (z.shape[-1],) * 2:
        raise ValueError('expected nonempty z[T,N,D], K[D,D]')
    if not (isinstance(width, (int, np.integer)) and isinstance(nfit, (int, np.integer))
            and 2 <= width <= nfit <= len(z)):
        raise ValueError('require 2 <= width <= nfit <= T')
    if not np.isfinite(z).all() or not np.isfinite(K).all():
        raise ValueError('nonfinite input')
    # Sufficient statistics per transition, averaged over nodes.
    xt = z[:-1].transpose(0, 2, 1)
    gram = xt @ z[:-1] / z.shape[1]
    cross = xt @ z[1:] / z.shape[1]
    G = gram[:nfit - 1].mean(axis=0)
    ridge = max(1e-12, 1e-3 * np.trace(G) / len(K))
    reg = ridge * np.eye(len(K))

    def spectrum(g, c):
        # Regularize towards the learned map, not the zero matrix.
        A = np.linalg.solve(g + reg, c + ridge * K.T).T
        return np.linalg.eigvals(A)

    ref = spectrum(G, cross[:nfit - 1].mean(axis=0))
    scores = np.zeros(len(z))
    for t in range(width - 1, len(z)):
        s = slice(t - width + 1, t)
        eig = spectrum(gram[s].mean(axis=0), cross[s].mean(axis=0))
        cost = np.abs(ref[:, None] - eig[None, :])
        scores[t] = cost[linear_sum_assignment(cost)].mean()
    return scores


def warning_records(timestamps, drift, threshold, width=5):
    """Yield time-aligned alerts; pass a frozen normal-validation threshold."""
    if len(timestamps) != len(drift) or not np.isfinite(threshold) or threshold < 0 or width < 2:
        raise ValueError('invalid threshold, width or timestamps')
    for t, (ts, score) in enumerate(zip(timestamps, drift)):
        yield dict(timestamp=ts, drift=float(score), threshold=float(threshold),
                   triggered=bool(t >= width - 1 and score > threshold))
