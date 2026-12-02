"""
Prueba piloto: CNN pequeña con cabeza euclídea frente a la misma CNN con cabeza en la bola de Poincaré.

Pregunta del piloto (factibilidad, no contraste de hipótesis): ¿el protocolo funciona de punta a punta y
qué orden de magnitud tienen las diferencias cuando se varía el grado de jerarquía de los datos?

Datos
  sintetico : imágenes 1x16x16 cuyas clases son las hojas de un árbol (profundidad 3, ramificación 3 -> 27 clases).
              alpha en [0, 1] controla la jerarquía: alpha = 1 -> cada hoja hereda los patrones de sus ancestros;
              alpha = 0 -> cada clase tiene un patrón independiente (sin jerarquía). Se mide delta_rel (Gromov).
  cifar100  : CIFAR-100 (100 clases, 20 superclases). Requiere internet la primera vez (torchvision).

Modelos (mismo extractor convolucional, misma dimensión d de la representación, mismo número de parámetros)
  euclidea      : z = f(x) en R^d -> capa lineal (d*K + K parámetros)
  poincare      : x = exp_0(f(x)) en la bola -> regresión logística multinomial de Poincaré (HNN++, d*K + K parámetros)
  poincare_clip : igual, pero recortando la norma de f(x) a r = 1 antes de exp_0 (Guo et al., 2022)

Requisitos: pip install torch torchvision scipy numpy matplotlib

Uso
  python src/piloto/piloto.py --dataset sintetico                    # barrido completo del piloto (CPU, ~minutos)
  python src/piloto/piloto.py --dataset cifar100 --epocas 15 --dims 16 64
  python src/piloto/piloto.py --tests                                # pruebas de las operaciones hiperbólicas
"""
import argparse, csv, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5


# ---------------------------------------------------------------- operaciones en la bola de Poincaré (c = 1)
def exp0(v):
    n = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    return torch.tanh(n) * v / n


def log0(x):
    n = x.norm(dim=-1, keepdim=True).clamp(EPS, 1 - EPS)
    return torch.atanh(n) * x / n


def mobius_add(x, y):
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * xy + y2) * x + (1 - x2) * y
    return num / (1 + 2 * xy + x2 * y2).clamp_min(EPS)


def proyectar(x, max_norm=1 - EPS):
    n = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    return torch.where(n > max_norm, x / n * max_norm, x)


def pruebas():
    torch.manual_seed(0)
    x = proyectar(torch.randn(500, 8, dtype=torch.float64) * 0.3)
    y = proyectar(torch.randn(500, 8, dtype=torch.float64) * 0.3)
    v = torch.randn(500, 8, dtype=torch.float64)
    cero = torch.zeros_like(x)
    res = {
        "x (+) 0 = x": (mobius_add(x, cero) - x).abs().max().item(),
        "0 (+) x = x": (mobius_add(cero, x) - x).abs().max().item(),
        "(-x) (+) x = 0": mobius_add(-x, x).abs().max().item(),
        "exp0(log0(x)) = x": (exp0(log0(x)) - x).abs().max().item(),
        "||exp0(v)|| < 1": exp0(v).norm(dim=-1).max().item(),
        "no conmutativa: max|x(+)y - y(+)x|": (mobius_add(x, y) - mobius_add(y, x)).abs().max().item(),
    }
    ok = (res["x (+) 0 = x"] < 1e-12 and res["0 (+) x = x"] < 1e-12 and res["(-x) (+) x = 0"] < 1e-12
          and res["exp0(log0(x)) = x"] < 1e-10 and res["||exp0(v)|| < 1"] < 1 and res["no conmutativa: max|x(+)y - y(+)x|"] > 1e-3)
    for k, val in res.items():
        print(f"  {k:40s} {val:.3e}")
    print("  RESULTADO:", "todas las propiedades se cumplen" if ok else "FALLA")
    return res, ok


# ---------------------------------------------------------------- cabezas de clasificación
class CabezaEuclidea(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.lin = nn.Linear(d, k)

    def forward(self, z):
        return self.lin(z), None


class CabezaPoincare(nn.Module):
    """MLR de Poincaré en la forma de Shimizu et al. (2021): por clase un vector z_k en R^d y un escalar r_k."""

    def __init__(self, d, k, recorte=None):
        super().__init__()
        self.z = nn.Parameter(torch.randn(k, d) * (1 / math.sqrt(d)))
        self.r = nn.Parameter(torch.zeros(k))
        self.recorte = recorte

    def forward(self, v):
        if self.recorte is not None:
            n = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
            v = v * torch.clamp(self.recorte / n, max=1.0)
        x = proyectar(exp0(v))
        lam = 2 / (1 - (x * x).sum(-1, keepdim=True)).clamp_min(EPS)          # factor conforme
        zn = self.z.norm(dim=-1).clamp_min(EPS)
        u = self.z / zn[:, None]
        arg = lam * (x @ u.T) * torch.cosh(2 * self.r) - (lam - 1) * torch.sinh(2 * self.r)
        return 2 * zn * torch.asinh(arg), x


class Red(nn.Module):
    def __init__(self, canales, d, k, cabeza):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(canales, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, d))
        if cabeza == "euclidea":
            self.h = CabezaEuclidea(d, k)
        elif cabeza == "poincare":
            self.h = CabezaPoincare(d, k)
        else:
            self.h = CabezaPoincare(d, k, recorte=1.0)

    def forward(self, x):
        return self.h(self.f(x))


# ---------------------------------------------------------------- datos sintéticos con jerarquía controlable
def campo_suave(rng, n=16, sigma=1.2):
    """Patrón aleatorio suave (ruido gaussiano filtrado), media 0 y norma 1."""
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(rng.normal(size=(n, n)), sigma, mode="wrap")
    img -= img.mean()
    return img / np.linalg.norm(img)


def sintetico(alpha, ramas=3, n_tr=200, n_te=100, ruido=0.05, semilla=0):
    """27 clases. Componente jerárquica: árbol de profundidad 3 y ramificación 3 (cada hoja suma los patrones de sus
    ancestros). Componente plana: las mismas 27 clases en una cuadrícula 3 x 9 (geometría euclídea, sin jerarquía).
    alpha mezcla ambas: 1 = árbol puro, 0 = cuadrícula pura. La superclase es el primer nivel del árbol, que coincide
    con la fila de la cuadrícula, así que la tarea y las etiquetas son las mismas en todos los escenarios."""
    rng = np.random.default_rng(1000 + semilla)
    hojas = list(np.ndindex(ramas, ramas, ramas))
    # 41 patrones suaves (39 nodos del árbol + 2 direcciones de la cuadrícula), ortonormalizados para que el árbol
    # sea exactamente un ultramétrico (0-hiperbólico) y la cuadrícula un plano euclídeo
    caminos = [c for l in range(1, 4) for c in np.ndindex(*([ramas] * l))]
    F_ = np.array([campo_suave(rng).ravel() for _ in range(len(caminos) + 2)]).T
    Q_, _ = np.linalg.qr(F_)
    Q_ = Q_.T.reshape(-1, 16, 16)
    nodos = {c: Q_[i] for i, c in enumerate(caminos)}
    patron = nodos.__getitem__
    A, B = Q_[-2], Q_[-1]
    jer, plano = [], []
    for h in hojas:
        jer.append(sum(patron(h[:l + 1]) for l in range(3)))
        fila, col = h[0], h[1] * ramas + h[2]                      # posición en la cuadrícula 3 x 9
        plano.append(fila * A * 1.6 + col * B * 0.55)
    jer, plano = np.array(jer), np.array(plano)
    escala = lambda P: P / np.mean(np.linalg.norm(P[:, None] - P[None], axis=(2, 3)))   # misma distancia media
    protos = alpha * escala(jer) + (1 - alpha) * escala(plano)
    protos = protos / np.mean(np.linalg.norm(protos[:, None] - protos[None], axis=(2, 3))) * 0.9
    def muestras(n):
        X, Y = [], []
        for c, p in enumerate(protos):
            X.append(p[None] + rng.normal(0, ruido, (n, 16, 16)))
            Y += [c] * n
        return np.concatenate(X)[:, None].astype(np.float32), np.array(Y)
    Xtr, Ytr = muestras(n_tr)
    Xte, Yte = muestras(n_te)
    superclase = np.array([h[0] for h in hojas])
    return Xtr, Ytr, Xte, Yte, superclase, protos


def centroides(X, Y):
    return np.array([X[Y == c].mean(0) for c in range(Y.max() + 1)])


def delta_rel(P, n=300, repeticiones=5, semilla=0):
    """delta-hiperbolicidad relativa (Gromov, con punto base; normalizada por el diámetro como en Khrulkov et al., 2020)."""
    rng = np.random.default_rng(semilla)
    vals = []
    for _ in range(repeticiones):
        Q = P[rng.choice(len(P), min(n, len(P)), replace=False)].reshape(min(n, len(P)), -1).astype(np.float64)
        D = np.sqrt(np.maximum(((Q[:, None] - Q[None]) ** 2).sum(-1), 0))
        A = 0.5 * (D[:, :1] + D[:1, :] - D)                     # productos de Gromov con base en el punto 0
        M = np.max(np.minimum(A[:, :, None], A[None, :, :]), axis=1)   # producto max-min
        vals.append(2 * np.max(M - A) / D.max())
    return float(np.mean(vals)), float(np.std(vals))


# ---------------------------------------------------------------- CIFAR-100 (para correr en local)
def cifar100(raiz="data"):
    import torchvision
    tr = torchvision.datasets.CIFAR100(raiz, train=True, download=True)
    te = torchvision.datasets.CIFAR100(raiz, train=False, download=True)
    norm = lambda a: ((a.astype(np.float32) / 255 - 0.5) / 0.25).transpose(0, 3, 1, 2)
    gruesas = np.array(_GRUESAS_CIFAR100)
    return norm(tr.data), np.array(tr.targets), norm(te.data), np.array(te.targets), gruesas


# superclase de cada una de las 100 clases finas de CIFAR-100 (orden estándar de etiquetas)
_GRUESAS_CIFAR100 = [4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11, 6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
                     0, 11, 1, 10, 12, 14, 16, 9, 11, 5, 5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
                     10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13, 16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
                     18, 1, 2, 15, 6, 0, 17, 8, 14, 13]


# ---------------------------------------------------------------- entrenamiento y evaluación
def entrenar(datos, cabeza, d, semilla, epocas, lote=128, lr=3e-3, devolver=False):
    """Entrena una red y devuelve la fila de métricas; con devolver=True, también la red y las normas en la bola."""
    Xtr, Ytr, Xte, Yte, superclase = datos
    torch.manual_seed(semilla); np.random.seed(semilla)
    k = int(Ytr.max()) + 1
    red = Red(Xtr.shape[1], d, k, cabeza)
    n_par_cabeza = sum(p.numel() for p in red.h.parameters())
    n_par = sum(p.numel() for p in red.parameters())
    opt = torch.optim.Adam(red.parameters(), lr=lr)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    no_finitos, t0 = 0, time.time()
    for ep in range(epocas):
        red.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), lote):
            idx = perm[i:i + lote]
            logits, _ = red(Xtr_t[idx])
            loss = F.cross_entropy(logits, Ytr_t[idx])
            if not torch.isfinite(loss):
                no_finitos += 1
                continue
            opt.zero_grad(); loss.backward(); opt.step()
    t_ent = time.time() - t0
    red.eval()
    preds, normas = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), 1000):
            logits, x = red(torch.from_numpy(Xte[i:i + 1000]))
            preds.append(logits.argmax(1).numpy())
            if x is not None:
                normas.append(x.norm(dim=-1).numpy())
    pred = np.concatenate(preds)
    fila = dict(cabeza=cabeza, d=d, semilla=semilla, parametros=n_par, parametros_cabeza=n_par_cabeza,
                exactitud=float((pred == Yte).mean()),
                exactitud_superclase=float((superclase[pred] == superclase[Yte]).mean()),
                lotes_no_finitos=no_finitos, segundos=round(t_ent, 1))
    if normas:
        nn_ = np.concatenate(normas)
        fila.update(norma_media=float(nn_.mean()), frac_norma_sobre_0_99=float((nn_ > 0.99).mean()))
    else:
        fila.update(norma_media=float("nan"), frac_norma_sobre_0_99=float("nan"))
    if devolver:
        return fila, red, (np.concatenate(normas) if normas else None)
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sintetico", choices=["sintetico", "cifar100"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 16])
    ap.add_argument("--cabezas", nargs="+", default=["euclidea", "poincare", "poincare_clip"])
    ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--epocas", type=int, default=12)
    ap.add_argument("--salida", default="data/piloto")
    ap.add_argument("--tests", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(a.salida, exist_ok=True)
    print("Pruebas de las operaciones hiperbólicas:")
    res_t, ok = pruebas()
    json.dump({"propiedades": res_t, "ok": ok}, open(os.path.join(a.salida, "pruebas.json"), "w"), indent=2)
    if a.tests:
        return
    filas, deltas = [], []
    escenarios = [(al,) for al in a.alphas] if a.dataset == "sintetico" else [(None,)]
    for (al,) in escenarios:
        if a.dataset == "sintetico":
            Xtr, Ytr, Xte, Yte, sup, protos = sintetico(al)
            dr, ds = delta_rel(centroides(Xte, Yte), n=27, repeticiones=1)
            deltas.append(dict(alpha=al, delta_rel=dr, delta_rel_sd=ds))
            print(f"\nalpha = {al}: delta_rel = {dr:.3f} ± {ds:.3f}")
        else:
            Xtr, Ytr, Xte, Yte, sup = cifar100()
        for d in a.dims:
            for cab in a.cabezas:
                for s in range(a.semillas):
                    f = entrenar((Xtr, Ytr, Xte, Yte, sup), cab, d, s, a.epocas)
                    f.update(dataset=a.dataset, alpha=al)
                    filas.append(f)
                    print(f"  d={d:3d} {cab:14s} semilla={s}  exactitud={f['exactitud']:.3f}  "
                          f"superclase={f['exactitud_superclase']:.3f}  no_finitos={f['lotes_no_finitos']}  {f['segundos']}s")
    with open(os.path.join(a.salida, f"resultados_{a.dataset}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    if deltas:
        json.dump(deltas, open(os.path.join(a.salida, "delta_rel.json"), "w"), indent=2)
    print("\nListo:", os.path.join(a.salida, f"resultados_{a.dataset}.csv"))


if __name__ == "__main__":
    main()
