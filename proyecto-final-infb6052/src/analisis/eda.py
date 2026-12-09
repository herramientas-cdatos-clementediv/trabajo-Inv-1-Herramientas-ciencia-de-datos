"""Análisis exploratorio (solo con entrenamiento, salvo los conteos de cada partición).

Sintéticos: prototipos y muestras con ruido, matrices de distancia entre centroides, delta_rel y calibración del ruido.
CIFAR-100 : escala de las características HOG, distancias entre centroides ordenadas por superclase y distancias
            dentro y entre superclases.
Uso: python -m src.analisis.eda
"""
import numpy as np
import pandas as pd

from src.comun.base import RAIZ, RESULTADOS, cargar_config, guardar_json, leer_json, registro
from src.comun.estilo import GRIS, TINTA, aplicar_estilo, guardar
from src.etl import sintetico as S
from src.etl.delta import centroides
from src.integracion import registro_sqlite as R

import matplotlib.pyplot as plt


def distancias(C):
    sq = (C * C).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * C @ C.T, 0))


def sintetico(cfg, log):
    conj = R.consultar("SELECT * FROM conjuntos WHERE tipo='sintetico' ORDER BY alpha")
    ruido = float(conj.ruido.iloc[0])
    # 1. prototipos y muestras
    fig, ejes = plt.subplots(3, 1, figsize=(9.2, 6.6))
    for ax, (alpha, con_ruido, titulo) in zip(ejes, [(0.0, False, "α = 0 (cuadrícula): prototipos"),
                                                       (1.0, False, "α = 1 (árbol): prototipos"),
                                                       (1.0, True, f"α = 1: una muestra por clase con ruido σ = {ruido}")]):
        X, y, sup, protos = S.generar(alpha, ruido, cfg)
        imgs = protos if not con_ruido else np.array([X[y == c][0] for c in range(len(protos))])
        lienzo = np.ones((3 * 17 - 1, 9 * 17 - 1)) * np.nan
        for c in range(27):
            f, k = divmod(c, 9)
            lienzo[f * 17:f * 17 + 16, k * 17:k * 17 + 16] = imgs[c]
        ax.imshow(lienzo, cmap="RdBu_r", vmin=-np.nanmax(np.abs(lienzo)), vmax=np.nanmax(np.abs(lienzo)))
        ax.set_title(titulo, loc="left", color=TINTA); ax.axis("off")
    fig.text(0.01, 0.005, "Filas = superclases (primer nivel del árbol). Color: intensidad del píxel (adimensional).",
             fontsize=8, color=GRIS)
    guardar(fig, "eda_sintetico_muestras")
    # 2. matrices de distancia entre centroides de entrenamiento
    fig, ejes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, alpha in zip(ejes, (0.0, 0.625, 1.0)):
        z = np.load(RAIZ / f"datos/procesados/sintetico/alpha_{alpha:.3f}.npz")
        Xtr = z["Xtr"] * z["de"] + z["media"]                    # vuelve a escala original para la geometría
        D = distancias(centroides(Xtr, z["ytr"]))
        im = ax.imshow(D, cmap="viridis")
        for b in (8.5, 17.5):
            ax.axhline(b, color="w", lw=0.8); ax.axvline(b, color="w", lw=0.8)
        dr = conj.loc[np.isclose(conj.alpha, alpha), "delta_rel_centroides"].item()
        ax.set_title(f"α = {alpha}  ·  δ_rel = {dr:.2f}", color=TINTA)
        ax.set_xticks([4, 13, 22], ["sup. 0", "sup. 1", "sup. 2"]); ax.set_yticks([])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    guardar(fig, "eda_sintetico_distancias")
    # 3. delta_rel por alfa y calibración del ruido
    cal = pd.DataFrame(leer_json(RESULTADOS / "etl" / "calibracion_ruido.json")["detalle"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(conj.alpha, conj.delta_rel_centroides, "o-", color=TINTA, label="centroides de entrenamiento")
    a.plot(conj.alpha, conj.delta_rel_prototipos, "s--", color="#2E5AAC", ms=4, label="prototipos sin ruido")
    a.errorbar(conj.alpha, conj.delta_rel_muestras, yerr=conj.delta_rel_muestras_de, fmt="^:", color="#C4622D",
               ms=4, capsize=2, label="300 muestras con ruido (5 rep.)")
    a.set_xlabel("α (peso del árbol)"); a.set_ylabel("δ_rel"); a.set_title("Jerarquía medida", loc="left")
    a.legend(frameon=False)
    for r, g in cal.groupby("ruido"):
        b.plot(g.alpha, g.exactitud_validacion, "o-", ms=3, lw=2.2 if np.isclose(r, ruido) else 1,
               color="#2E5AAC" if np.isclose(r, ruido) else "#B9BDC7", label=f"σ = {r}" + (" (elegido)" if np.isclose(r, ruido) else ""))
    b.axhline(cfg["sintetico"]["ruido_umbral_techo"], color="#C4622D", ls="--", lw=1)
    b.set_xlabel("α"); b.set_ylabel("exactitud de validación"); b.set_ylim(0, 1.02)
    b.set_title("Calibración del ruido (regresión logística)", loc="left"); b.legend(frameon=False, ncol=2, fontsize=7.5)
    guardar(fig, "eda_sintetico_delta_y_calibracion")
    # tabla de calidad
    filas = []
    for r in conj.itertuples():
        z = np.load(RAIZ / r.ruta)
        Xall = np.concatenate([z["Xtr"], z["Xva"], z["Xte"]])
        filas.append(dict(alpha=r.alpha, n=len(Xall), faltantes=int(np.isnan(Xall).sum()),
                          no_finitos=int((~np.isfinite(Xall)).sum()),
                          duplicados=int(len(Xall) - len(np.unique(Xall.round(12), axis=0))),
                          media_train=float(z["Xtr"].mean()), de_train=float(z["Xtr"].std()),
                          atipicos_abs_z_mayor_4=float((np.abs(z["Xtr"]) > 4).mean()),
                          delta_rel_centroides=r.delta_rel_centroides))
    pd.DataFrame(filas).to_csv(RESULTADOS / "etl" / "calidad_sintetico.csv", index=False)
    log.info("EDA sintético: 3 figuras y calidad_sintetico.csv")


def cifar(cfg, log):
    ruta = RAIZ / "datos/procesados/cifar100/hog.npz"
    if not ruta.exists():
        log.info("CIFAR-100 no procesado: se omite su EDA")
        return
    z = np.load(ruta)
    meta = leer_json(RESULTADOS / "etl" / "cifar100_resumen.json")
    sup = np.array(meta["superclase_de_cada_clase"])
    Xtr, ytr = z["Xtr"].astype(np.float64), z["ytr"]
    C = centroides(Xtr, ytr)
    orden = np.argsort(sup, kind="stable")
    D = distancias(C)
    mismo = sup[:, None] == sup[None]
    iu = np.triu_indices(100, 1)
    dentro, entre = D[iu][mismo[iu]], D[iu][~mismo[iu]]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    a.plot(z["media"], color=TINTA, lw=0.8, label="media")
    a.fill_between(np.arange(len(z["media"])), z["media"] - z["de"], z["media"] + z["de"], color="#B9BDC7", alpha=0.6, label="± DE")
    a.set_xlabel("índice de la característica HOG"); a.set_ylabel("valor (sin estandarizar)")
    a.set_title("Escala de las 324 características (train)", loc="left"); a.legend(frameon=False)
    im = b.imshow(D[np.ix_(orden, orden)], cmap="viridis"); b.grid(False)
    for k in range(1, 20):
        b.axhline(k * 5 - 0.5, color="w", lw=0.3); b.axvline(k * 5 - 0.5, color="w", lw=0.3)
    b.set_title("Distancias entre centroides\n(ordenadas por superclase)", loc="left"); b.set_xticks([]); b.set_yticks([])
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.03)
    bins = np.linspace(D[iu].min(), D[iu].max(), 40)
    c.hist(entre, bins=bins, density=True, color="#B9BDC7", label=f"entre superclases (n={len(entre)})")
    c.hist(dentro, bins=bins, density=True, color="#2E5AAC", alpha=0.75, label=f"dentro de superclase (n={len(dentro)})")
    c.set_xlabel("distancia euclídea entre centroides"); c.set_ylabel("densidad")
    c.set_title("¿Las superclases agrupan?", loc="left"); c.legend(frameon=False, fontsize=7.5)
    guardar(fig, "eda_cifar100_hog")
    res = {"distancia_media_dentro_superclase": float(dentro.mean()), "distancia_media_entre_superclases": float(entre.mean()),
           "razon_dentro_entre": float(dentro.mean() / entre.mean()),
           "auc_dentro_menor_que_entre": float((dentro[:, None] < entre[None]).mean()),
           "delta_rel_centroides": meta["delta_rel_centroides"], "delta_rel_muestras": meta["delta_rel_muestras"],
           "atipicos_abs_z_mayor_4": float((np.abs(Xtr) > 4).mean())}
    guardar_json(res, RESULTADOS / "etl" / "eda_cifar100.json")
    log.info(f"EDA CIFAR-100: {res}")


def ejecutar():
    cfg = cargar_config()
    aplicar_estilo()
    log = registro("eda")
    sintetico(cfg, log)
    cifar(cfg, log)


if __name__ == "__main__":
    ejecutar()
