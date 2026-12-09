"""Extractor MLP común + cuatro cabezas de clasificación con igual número de parámetros (dK + K), en NumPy.

    h = ReLU(X W1 + b1)                      capa oculta
    v = h W2 + b2                            representación en R^d (salida del extractor)

Cabezas (K clases):
    euclidea          logits = v A + c
    euclidea_recorte  logits = clip(v) A + c                       control: mismo recorte, sin curvatura
    poincare          x = exp0(v);        logits_k = 2||z_k|| asinh(lambda_x <x, z_k/||z_k||> cosh(2 r_k) - (lambda_x - 1) sinh(2 r_k))
    poincare_recorte  x = exp0(clip(v));  igual que la anterior                                     (Guo et al., 2022)

La regresión logística multinomial de Poincaré es la de Shimizu et al. (2021, HNN++): sus parámetros z_k y r_k
son euclídeos, de modo que basta Adam y no hace falta descenso riemanniano. Pérdida: entropía cruzada con softmax.
Todas las derivadas están escritas a mano y se verifican en tests/test_gradientes.py.
"""
import numpy as np

from src.geometria import poincare as P

CABEZAS = ("euclidea", "euclidea_recorte", "poincare", "poincare_recorte")


class Red:
    def __init__(self, n_entrada, oculta, d, k, cabeza, rng, radio=1.0):
        if cabeza not in CABEZAS:
            raise ValueError(f"cabeza desconocida: {cabeza}")
        self.cabeza, self.radio, self.d, self.k = cabeza, radio, d, k
        self.hiperbolica = cabeza.startswith("poincare")
        self.recorte = cabeza.endswith("recorte")
        p = {
            "W1": rng.normal(0, np.sqrt(2.0 / n_entrada), (n_entrada, oculta)),
            "b1": np.zeros(oculta),
            "W2": rng.normal(0, np.sqrt(1.0 / oculta), (oculta, d)),
            "b2": np.zeros(d),
        }
        if self.hiperbolica:
            p["Z"] = rng.normal(0, np.sqrt(1.0 / d), (d, k))
            p["r"] = np.zeros(k)
        else:
            p["A"] = rng.normal(0, np.sqrt(1.0 / d), (d, k))
            p["c"] = np.zeros(k)
        self.p = p

    def n_parametros(self, solo_cabeza=False):
        claves = ("Z", "r", "A", "c") if solo_cabeza else tuple(self.p)
        return int(sum(self.p[c].size for c in claves if c in self.p))

    # ------------------------------------------------------------------ propagación
    def representacion(self, X):
        h_pre = X @ self.p["W1"] + self.p["b1"]
        h = np.maximum(h_pre, 0.0)
        v = h @ self.p["W2"] + self.p["b2"]
        return h_pre, h, v

    def adelante(self, X):
        """Devuelve (logits, cache). cache['x'] son los puntos en la bola (None en las cabezas euclídeas)."""
        h_pre, h, v = self.representacion(X)
        vr = P.recortar(v, self.radio) if self.recorte else v
        c = {"X": X, "h_pre": h_pre, "h": h, "v": v, "vr": vr, "x": None}
        if not self.hiperbolica:
            return vr @ self.p["A"] + self.p["c"], c
        x = P.exp0(vr)
        lam = P.factor_conforme(x)                                  # (n, 1)
        Z, r = self.p["Z"], self.p["r"]
        a = np.maximum(np.sqrt(np.sum(Z * Z, axis=0)), P.EPS_NORMA)  # (K,)
        U = Z / a
        Pm = x @ U                                                  # (n, K)
        C, S = np.cosh(2 * r), np.sinh(2 * r)
        arg = lam * Pm * C - (lam - 1) * S
        logits = 2 * a * np.arcsinh(arg)
        c.update(x=x, lam=lam, a=a, U=U, Pm=Pm, C=C, S=S, arg=arg)
        return logits, c

    # ------------------------------------------------------------------ retropropagación
    def atras(self, c, G):
        """Gradientes de la pérdida respecto de todos los parámetros, dado G = dL/dlogits (n, K)."""
        g = {}
        if not self.hiperbolica:
            g["A"] = c["vr"].T @ G
            g["c"] = G.sum(0)
            dvr = G @ self.p["A"].T
        else:
            a, U, Pm, C, S, arg, lam, x = (c[k] for k in ("a", "U", "Pm", "C", "S", "arg", "lam", "x"))
            Garg = G * 2 * a / np.sqrt(1 + arg * arg)
            da = np.sum(G * 2 * np.arcsinh(arg), axis=0)
            g["r"] = np.sum(Garg * (2 * lam * Pm * S - 2 * (lam - 1) * C), axis=0)
            dP = Garg * lam * C
            dlam = np.sum(Garg * (Pm * C - S), axis=1, keepdims=True)
            dU = x.T @ dP
            g["Z"] = (dU - U * np.sum(U * dU, axis=0)) / a + U * da
            dx = dP @ U.T + dlam * lam * lam * x                     # d lambda / dx = lambda^2 x
            dvr = P.exp0_atras(c["vr"], dx)
        dv = P.recortar_atras(c["v"], dvr, self.radio) if self.recorte else dvr
        g["W2"] = c["h"].T @ dv
        g["b2"] = dv.sum(0)
        dh = (dv @ self.p["W2"].T) * (c["h_pre"] > 0)
        g["W1"] = c["X"].T @ dh
        g["b1"] = dh.sum(0)
        return g

    def perdida_y_gradientes(self, X, y):
        logits, c = self.adelante(X)
        L, G = entropia_cruzada(logits, y)
        return L, self.atras(c, G), c


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropia_cruzada(logits, y):
    """Pérdida media y su gradiente respecto de los logits: (softmax - one_hot) / n."""
    n = len(y)
    z = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    L = float(np.mean(lse - z[np.arange(n), y]))
    G = softmax(logits)
    G[np.arange(n), y] -= 1.0
    return L, G / n


class Adam:
    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, beta1, beta2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def paso(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
