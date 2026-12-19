"""Causal local Koopman operator spectra used as state monitors."""
import numpy as np


def operator_spectra(z, K, nfit, width=5):
    """Return local eigenvalues [T,D]; row t depends on latent states only up to t."""
    z = np.asarray(z, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if z.ndim != 3 or min(z.shape) == 0 or K.shape != (z.shape[-1],) * 2:
        raise ValueError('expected nonempty z[T,N,D], K[D,D]')
    if not (isinstance(width, (int, np.integer)) and isinstance(nfit, (int, np.integer))
            and 2 <= width <= nfit <= len(z)):
        raise ValueError('require 2 <= width <= nfit <= T')
    if not np.isfinite(z).all() or not np.isfinite(K).all():
        raise ValueError('nonfinite input')
    # Same sufficient statistics and regularization as detect.spectral_warning.
    xt = z[:-1].transpose(0, 2, 1)
    gram = xt @ z[:-1] / z.shape[1]
    cross = xt @ z[1:] / z.shape[1]
    G = gram[:nfit - 1].mean(axis=0)
    ridge = max(1e-12, 1e-3 * np.trace(G) / len(K))
    reg = ridge * np.eye(len(K))
    eig = np.full((len(z), len(K)), np.nan + 1j * np.nan)
    for t in range(width - 1, len(z)):
        sl = slice(t - width + 1, t)
        g, c = gram[sl].mean(axis=0), cross[sl].mean(axis=0)
        A = np.linalg.solve(g + reg, c + ridge * K.T).T
        eig[t] = np.linalg.eigvals(A)
    return eig


def radius_trigger(z, K, nfit, calibration, test, width=5, alpha=.05):
    """Two-sided empirical calibration tail; no labels or future states."""
    eig = operator_spectra(z, K, nfit, width)
    radii = np.abs(eig).max(axis=1)
    cal = np.asarray(calibration)
    if not np.isfinite(radii[cal]).all():
        raise ValueError('calibration includes warm-up rows')
    center = float(np.median(radii[cal]))
    deviation = np.abs(radii - center)
    limit = float(np.quantile(deviation[cal], 1 - alpha))
    trigger = deviation > limit
    return radii, trigger, dict(center=center, limit=limit, alpha=alpha)
