"""Node contributions to residual modal energy, with K acting on columns."""
import numpy as np


def modal_scores(z, K):
    """Return per-node and per-mode sums of squared coefficient magnitudes."""
    z = np.asarray(z, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if z.ndim != 3 or min(z.shape) == 0 or K.shape != (z.shape[-1],) * 2:
        raise ValueError('expected nonempty z[T,N,D], K[D,D]')
    if not np.isfinite(z).all() or not np.isfinite(K).all():
        raise ValueError('nonfinite input')
    eig, V = np.linalg.eig(K)
    V = V[:, np.argsort(-np.abs(eig), kind='stable')]
    inverse = np.linalg.pinv(V, rcond=1e-8)
    residual = z[1:] - z[:-1] @ K.T
    # V c = r for columns, hence c_row = r_row (V^+)^T (no conjugation).
    energy = np.abs(residual @ inverse.T) ** 2
    nodes = np.zeros(z.shape[:2])
    modes = np.zeros((len(z), len(K)))
    nodes[1:] = energy.sum(axis=2)
    modes[1:] = energy.sum(axis=1)
    return nodes, modes


def rank_alerts(node_scores, alarms, node_ids, k=5):
    """Yield (index, [(node_id, score), ...]); abstain on zero evidence."""
    scores = np.asarray(node_scores)
    if scores.shape != (len(alarms), len(node_ids)) or k < 1:
        raise ValueError('unaligned node IDs/alarms or invalid k')
    for t in np.flatnonzero(alarms):
        order = np.argsort(-scores[t], kind='stable')[:k]
        yield int(t), [(node_ids[i], float(scores[t, i])) for i in order if scores[t, i] > 0]
