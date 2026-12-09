"""ETL de los datos sintéticos con jerarquía controlada (OE2).

Extracción  : generador árbol <-> cuadrícula (portado del piloto a NumPy puro + SciPy). 27 clases = hojas de un árbol
              de profundidad 3 y ramificación 3; alfa mezcla el árbol (alfa = 1) con una cuadrícula 3 x 9 (alfa = 0).
              Los 41 patrones se ortonormalizan, así el árbol puro es un ultramétrico (delta = 0) y la cuadrícula un plano.
              La superclase (primer nivel del árbol) es la fila de la cuadrícula: las etiquetas no cambian con alfa.
Validación  : forma, valores finitos, rango de etiquetas, balance por clase y partición, IDs únicos y disjuntos.
Transformación: imágenes 16 x 16 -> vector de 256; estandarización por píxel con media y DE de ENTRENAMIENTO.
Carga       : datos/procesados/sintetico/alpha_<a>.npz (se regenera; no se versiona), manifiesto de particiones con IDs y
              SHA-256 en datos/particiones/, y una fila por conjunto en la tabla 'conjuntos' de SQLite.

Uso: python -m src.etl.sintetico [--calibrar]
"""
import argparse

import numpy as np
from scipy.ndimage import gaussian_filter

from src.comun.base import PARTICIONES, PROCESADOS, RESULTADOS, cargar_config, guardar_json, registro, sha256_archivo
from src.etl.delta import centroides, delta_rel_exacto, delta_rel_muestreado
from src.integracion import registro_sqlite as R

DIR = PROCESADOS / "sintetico"


def _campo_suave(rng, lado, sigma=1.2):
    img = gaussian_filter(rng.normal(size=(lado, lado)), sigma, mode="wrap")
    img -= img.mean()
    return img / np.linalg.norm(img)


def prototipos(alpha, cfg):
    """Prototipo (lado x lado) de cada una de las 27 clases y su superclase. Los patrones no dependen de alfa."""
    s = cfg["sintetico"]
    ramas, lado = s["ramificacion"], s["lado"]
    rng = np.random.default_rng(s["semilla_datos"])
    caminos = [c for nivel in range(1, s["profundidad"] + 1) for c in np.ndindex(*([ramas] * nivel))]
    F = np.array([_campo_suave(rng, lado).ravel() for _ in range(len(caminos) + 2)]).T
    Q, _ = np.linalg.qr(F)
    Q = Q.T.reshape(-1, lado, lado)
    nodo = {c: Q[i] for i, c in enumerate(caminos)}
    A, B = Q[-2], Q[-1]
    hojas = list(np.ndindex(*([ramas] * s["profundidad"])))
    jer = np.array([sum(nodo[h[:l + 1]] for l in range(s["profundidad"])) for h in hojas])
    plano = np.array([h[0] * A * 1.6 + (h[1] * ramas + h[2]) * B * 0.55 for h in hojas])

    def dist_media(Pt):
        return np.mean(np.linalg.norm(Pt[:, None] - Pt[None], axis=(2, 3)))

    protos = alpha * jer / dist_media(jer) + (1 - alpha) * plano / dist_media(plano)
    protos = protos / dist_media(protos) * 0.9
    return protos, np.array([h[0] for h in hojas])


def generar(alpha, ruido, cfg):
    """Imágenes (n, lado, lado), etiquetas y superclase. El ruido usa su propia semilla, igual para todo alfa."""
    s = cfg["sintetico"]
    protos, superclase = prototipos(alpha, cfg)
    rng = np.random.default_rng(s["semilla_datos"] + 1)
    m, lado = s["muestras_por_clase"], s["lado"]
    X = np.concatenate([p[None] + rng.normal(0, ruido, (m, lado, lado)) for p in protos])
    y = np.repeat(np.arange(len(protos)), m)
    return X, y, superclase, protos


def particionar(y, cfg):
    """Partición estratificada por clase. Regla de redondeo: n_tr = round(f_tr * m), n_va = round(f_va * m), resto prueba."""
    s = cfg["sintetico"]
    f = s["fracciones"]
    rng = np.random.default_rng(s["semilla_particion"])
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr, n_va = round(f["entrenamiento"] * len(idx)), round(f["validacion"] * len(idx))
        tr += list(idx[:n_tr]); va += list(idx[n_tr:n_tr + n_va]); te += list(idx[n_tr + n_va:])
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def validar(X, y, ids, particion, k):
    problemas = []
    if X.ndim != 3 or X.shape[0] != len(y):
        problemas.append(f"forma inesperada {X.shape}")
    if not np.all(np.isfinite(X)):
        problemas.append("valores no finitos")
    if y.min() < 0 or y.max() >= k:
        problemas.append("etiquetas fuera de rango")
    if len(set(ids)) != len(ids):
        problemas.append("IDs duplicados")
    conj = [set(particion[n]) for n in ("entrenamiento", "validacion", "prueba")]
    if conj[0] & conj[1] or conj[0] & conj[2] or conj[1] & conj[2]:
        problemas.append("particiones no disjuntas")
    if sum(len(c) for c in conj) != len(y):
        problemas.append("la partición no cubre todos los registros")
    conteos = {n: np.bincount(y[particion[n]], minlength=k).tolist() for n in particion}
    for n, c in conteos.items():
        if len(set(c)) != 1:
            problemas.append(f"{n} desbalanceado: {c}")
    if problemas:
        raise ValueError("; ".join(problemas))
    return conteos


def ruta_alpha(alpha):
    return DIR / f"alpha_{alpha:.3f}.npz"


def procesar(alpha, ruido, cfg, log):
    X, y, superclase, protos = generar(alpha, ruido, cfg)
    k = len(protos)
    ids = np.array([f"SIN-{i + 1:05d}" for i in range(len(y))])
    tr, va, te = particionar(y, cfg)
    part = {"entrenamiento": tr, "validacion": va, "prueba": te}
    conteos = validar(X, y, ids, part, k)
    Xf = X.reshape(len(X), -1)
    media, de = Xf[tr].mean(0), Xf[tr].std(0)
    if np.any(de == 0):
        raise ValueError("píxel constante en entrenamiento: no se puede estandarizar")
    Z = (Xf - media) / de
    dr_c = delta_rel_exacto(centroides(Xf[tr], y[tr]))
    dr_p = delta_rel_exacto(protos.reshape(k, -1))
    dr_m, dr_s = delta_rel_muestreado(Xf[tr], n=300, repeticiones=5, semilla=0)
    DIR.mkdir(parents=True, exist_ok=True)
    ruta = ruta_alpha(alpha)
    np.savez(ruta, Xtr=Z[tr], ytr=y[tr], Xva=Z[va], yva=y[va], Xte=Z[te], yte=y[te], superclase=superclase,
             ids_tr=ids[tr], ids_va=ids[va], ids_te=ids[te], media=media, de=de)
    sha = sha256_archivo(ruta)
    manifiesto = {
        "conjunto": f"sintetico_a{alpha:.3f}", "alpha": alpha, "ruido": ruido, "sha256_npz": sha,
        "regla": "estratificada por clase 60/20/20 con semilla " + str(cfg["sintetico"]["semilla_particion"]),
        "conteos_por_clase": conteos,
        "ids": {n: ids[i].tolist() for n, i in part.items()},
    }
    guardar_json(manifiesto, PARTICIONES / f"sintetico_a{alpha:.3f}.json")
    fila = dict(conjunto=f"sintetico_a{alpha:.3f}", tipo="sintetico", alpha=alpha, ruido=ruido, n_clases=k,
                n_entrenamiento=len(tr), n_validacion=len(va), n_prueba=len(te), n_caracteristicas=Z.shape[1],
                delta_rel_centroides=dr_c, delta_rel_prototipos=dr_p, delta_rel_muestras=dr_m,
                delta_rel_muestras_de=dr_s, sha256=sha, ruta=str(ruta.relative_to(DIR.parents[2])).replace("\\", "/"))
    R.registrar_conjunto(fila)
    log.info(f"alpha={alpha:.3f} ruido={ruido} | n={len(y)} ({len(tr)}/{len(va)}/{len(te)}) | "
             f"delta_rel centroides={dr_c:.4f} prototipos={dr_p:.4f} muestras={dr_m:.4f}±{dr_s:.4f} | sha256={sha[:12]}")
    return fila


def calibrar_ruido(cfg, log):
    """Elige el ruido ANTES de cualquier experimento, solo con validación y un modelo de referencia ajeno a las cabezas.

    Regla (configuracion/config.json): el menor ruido de la grilla con el que la regresión logística multinomial no
    supera el umbral de techo en ningún alfa. Así ninguna condición queda en el techo de exactitud (efecto observado en
    el piloto) sin volver la tarea innecesariamente difícil.
    """
    from sklearn.linear_model import LogisticRegression
    s = cfg["sintetico"]
    filas, elegido = [], None
    for ruido in s["ruido_grilla"]:
        exactitudes = []
        for alpha in s["alphas"]:
            X, y, _, _ = generar(alpha, ruido, cfg)
            tr, va, _ = particionar(y, cfg)
            Xf = X.reshape(len(X), -1)
            media, de = Xf[tr].mean(0), Xf[tr].std(0)
            lr = LogisticRegression(max_iter=3000).fit((Xf[tr] - media) / de, y[tr])   # regularización por defecto
            acc = float(lr.score((Xf[va] - media) / de, y[va]))
            exactitudes.append(acc)
            filas.append({"ruido": ruido, "alpha": alpha, "exactitud_validacion": acc})
        log.info(f"ruido={ruido}: exactitud de validación por alfa = {[round(a, 3) for a in exactitudes]}")
        if elegido is None and max(exactitudes) <= s["ruido_umbral_techo"]:
            elegido = ruido
    if elegido is None:
        raise RuntimeError("ningún ruido de la grilla cumple la regla; ampliar la grilla")
    guardar_json({"regla": s["ruido_regla"], "umbral": s["ruido_umbral_techo"], "elegido": elegido, "detalle": filas},
                 RESULTADOS / "etl" / "calibracion_ruido.json")
    log.info(f"ruido elegido: {elegido}")
    return elegido


def ejecutar(calibrar=True):
    cfg = cargar_config()
    log = registro("etl_sintetico")
    R.crear_esquema()
    ruta_cal = RESULTADOS / "etl" / "calibracion_ruido.json"
    if calibrar or not ruta_cal.exists():
        ruido = calibrar_ruido(cfg, log)
    else:
        from src.comun.base import leer_json
        ruido = leer_json(ruta_cal)["elegido"]
        log.info(f"ruido tomado de {ruta_cal.name}: {ruido}")
    filas = [procesar(a, ruido, cfg, log) for a in cfg["sintetico"]["alphas"]]
    drs = [f["delta_rel_centroides"] for f in filas]
    monotono = all(b <= a + 1e-12 for a, b in zip(drs, drs[1:])) and drs[-1] < drs[0]
    guardar_json({"ruido": ruido, "conjuntos": filas, "delta_rel_monotono_no_creciente": monotono},
                 RESULTADOS / "etl" / "sintetico_resumen.json")
    log.info(f"delta_rel de centroides por alfa: {[round(d, 4) for d in drs]} | monótono no creciente: {monotono}")
    return filas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-calibrar", action="store_true", help="reutiliza el ruido de resultados/etl/calibracion_ruido.json")
    a = ap.parse_args()
    ejecutar(calibrar=not a.sin_calibrar)
