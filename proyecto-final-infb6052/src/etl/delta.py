"""delta-hiperbolicidad relativa de Gromov (Khrulkov et al., 2020).

Para un conjunto finito con distancias d, con punto base w y productos de Gromov
    (x|y)_w = (d(x,w) + d(y,w) - d(x,y)) / 2,
delta es el menor valor tal que (x|z)_w >= min((x|y)_w, (y|z)_w) - delta para toda terna; se calcula como
max(M - A), con A la matriz de productos y M su producto max-min. Se normaliza por el diámetro:
    delta_rel = 2 delta / diam,  en [0, 1];  0 para un árbol (ultramétrico) y cercano a 1 para datos sin jerarquía.
"""
import numpy as np


def delta_rel_exacto(Q):
    """delta_rel de todos los puntos de Q (n, p), con el primer punto como base."""
    Q = np.asarray(Q, dtype=np.float64).reshape(len(Q), -1)
    sq = np.sum(Q * Q, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Q @ Q.T, 0.0))
    np.fill_diagonal(D, 0.0)
    A = 0.5 * (D[:, :1] + D[:1, :] - D)
    M = np.max(np.minimum(A[:, :, None], A[None, :, :]), axis=1)
    diam = D.max()
    if diam <= 0:
        raise ValueError("todos los puntos coinciden: delta_rel no está definido")
    return float(2 * np.max(M - A) / diam)


def delta_rel_muestreado(X, n=300, repeticiones=5, semilla=0):
    """Media y desviación estándar de delta_rel en submuestras aleatorias de n puntos (procedimiento de Khrulkov)."""
    rng = np.random.default_rng(semilla)
    n = min(n, len(X))
    vals = [delta_rel_exacto(X[rng.choice(len(X), n, replace=False)]) for _ in range(repeticiones)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if repeticiones > 1 else 0.0


def centroides(X, y):
    return np.array([X[y == c].mean(0) for c in np.unique(y)])
