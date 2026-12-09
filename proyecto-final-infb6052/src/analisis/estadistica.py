"""Análisis estadístico preregistrado (configuracion/protocolo_preregistrado.md), leído desde SQLite.

Salidas en resultados/analisis/: deltas por semilla, contrastes por condición, H1, H2, H3 y un resumen JSON.
Uso: python -m src.analisis.estadistica
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.comun.base import RESULTADOS, cargar_config, guardar_json, registro
from src.integracion import registro_sqlite as R

SALIDA = RESULTADOS / "analisis"
REFERENCIA = "euclidea"
COMPARADAS = ["euclidea_recorte", "poincare", "poincare_recorte"]
HIPERBOLICAS = ["poincare", "poincare_recorte"]


def holm(p):
    """p-valores ajustados por Holm (paso a paso hacia abajo), en el orden original."""
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajust[i] = acumulado
    return ajust


def ic_bootstrap(x, B, semilla, nivel=0.95):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(semilla)
    medias = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def wilcoxon(x):
    x = np.asarray(x, dtype=float)
    if np.allclose(x, 0):
        return 1.0
    return float(stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)


def corridas_evaluacion():
    return R.consultar("""SELECT c.*, j.tipo, j.alpha, j.delta_rel_centroides AS delta_rel
                          FROM corridas c JOIN conjuntos j ON j.conjunto = c.conjunto
                          WHERE c.fase = 'evaluacion'""")


def deltas(ev):
    """Una fila por (conjunto, d, cabeza comparada, semilla) con Delta de exactitud, pérdida log, F1 y superclase."""
    claves = ["conjunto", "tipo", "alpha", "delta_rel", "d", "semilla"]
    metr = ["prueba_exactitud", "prueba_perdida_log", "prueba_f1_macro", "prueba_exactitud_superclase"]
    ref = ev[ev.cabeza == REFERENCIA][claves + metr]
    filas = []
    for cab in COMPARADAS:
        m = ev[ev.cabeza == cab][claves + metr].merge(ref, on=claves, suffixes=("", "_ref"), validate="one_to_one")
        out = m[claves].copy()
        out["cabeza"] = cab
        out["delta_exactitud"] = m.prueba_exactitud - m.prueba_exactitud_ref
        out["delta_perdida_log"] = m.prueba_perdida_log - m.prueba_perdida_log_ref
        out["delta_f1_macro"] = m.prueba_f1_macro - m.prueba_f1_macro_ref
        out["delta_superclase"] = m.prueba_exactitud_superclase - m.prueba_exactitud_superclase_ref
        filas.append(out)
    return pd.concat(filas, ignore_index=True)


def contrastes(D, cfg):
    e = cfg["evaluacion"]
    filas = []
    for (tipo, conj, alpha, dr, d, cab), g in D.groupby(["tipo", "conjunto", "alpha", "delta_rel", "d", "cabeza"], dropna=False):
        lo, hi = ic_bootstrap(g.delta_exactitud, e["bootstrap_remuestreos"], e["semilla_bootstrap"])
        lo_l, hi_l = ic_bootstrap(g.delta_perdida_log, e["bootstrap_remuestreos"], e["semilla_bootstrap"])
        filas.append(dict(tipo=tipo, conjunto=conj, alpha=alpha, delta_rel=dr, d=d, cabeza=cab, n=len(g),
                          delta_media=g.delta_exactitud.mean(), ic_inf=lo, ic_sup=hi,
                          p_wilcoxon=wilcoxon(g.delta_exactitud),
                          delta_log_media=g.delta_perdida_log.mean(), ic_log_inf=lo_l, ic_log_sup=hi_l,
                          delta_f1_media=g.delta_f1_macro.mean(), delta_superclase_media=g.delta_superclase.mean(),
                          gana=(g.delta_exactitud > 0).sum(), pierde=(g.delta_exactitud < 0).sum()))
    C = pd.DataFrame(filas)
    C["p_holm"] = np.nan
    for tipo, idx in C.groupby("tipo").groups.items():          # una familia por tipo de conjunto
        C.loc[idx, "p_holm"] = holm(C.loc[idx, "p_wilcoxon"])
    C["significativo"] = C.p_holm < e["alfa_estadistico"]
    return C.sort_values(["tipo", "cabeza", "d", "delta_rel"], ascending=[True, True, True, False])


def h1(D, cfg):
    S = D[(D.tipo == "sintetico") & D.cabeza.isin(HIPERBOLICAS + ["euclidea_recorte"])]
    filas = []
    for (cab, d), g in S.groupby(["cabeza", "d"]):
        r = stats.spearmanr(g.delta_rel, g.delta_exactitud)
        filas.append(dict(cabeza=cab, d=d, n=len(g), rho=float(r.statistic), p=float(r.pvalue)))
    H = pd.DataFrame(filas)
    hip = H.cabeza.isin(HIPERBOLICAS)
    H["p_holm"] = np.nan
    H.loc[hip, "p_holm"] = holm(H.loc[hip, "p"])          # familia preregistrada: 2 cabezas hiperbólicas x 4 d
    H["a_favor"] = hip & (H.rho < 0) & (H.p_holm < cfg["evaluacion"]["alfa_estadistico"])
    return H


def h2(D, cfg):
    e = cfg["evaluacion"]
    S = D[(D.tipo == "sintetico") & (D.alpha >= 0.5)]
    filas = []
    for cab, g in S.groupby("cabeza"):
        por = g.groupby(["d", "semilla"]).delta_exactitud.mean().unstack("d")
        dif = (por[4] - por[32]).values
        lo, hi = ic_bootstrap(dif, e["bootstrap_remuestreos"], e["semilla_bootstrap"])
        filas.append(dict(cabeza=cab, n=len(dif), delta_d4=float(por[4].mean()), delta_d32=float(por[32].mean()),
                          diferencia=float(dif.mean()), ic_inf=lo, ic_sup=hi, a_favor=bool(lo > 0)))
    return pd.DataFrame(filas)


def h3(ev):
    S = ev[ev.cabeza.isin(HIPERBOLICAS)].copy()
    med = S.groupby(["conjunto", "d", "cabeza"]).val_exactitud.transform("median")
    S["colapso"] = S.val_exactitud < 0.5 * med
    T = (S.groupby(["tipo", "conjunto", "alpha", "delta_rel", "d", "cabeza"], dropna=False)
         .agg(frac_borde=("frac_norma_sobre_0_99", "mean"), norma_media=("norma_media", "mean"),
              norma_p50=("norma_p50", "mean"), colapsos=("colapso", "sum"), no_finitos=("lotes_no_finitos", "sum"),
              n=("semilla", "count")).reset_index())
    sint = T[T.tipo == "sintetico"]
    pv = sint.pivot_table(index="d", columns="cabeza", values="frac_borde", aggfunc="mean")
    borde_mayor = bool((pv["poincare"] > pv["poincare_recorte"]).all())
    p0 = sint[(sint.cabeza == "poincare") & (sint.alpha == 0.0)]
    p1 = sint[(sint.cabeza == "poincare") & (sint.alpha == 1.0)]
    inest0 = int(p0.colapsos.sum() + p0.no_finitos.sum())
    inest1 = int(p1.colapsos.sum() + p1.no_finitos.sum())
    veredicto = {"frac_borde_poincare_mayor_que_recorte_en_todas_las_d": borde_mayor,
                 "colapsos_mas_no_finitos_alpha0": inest0, "colapsos_mas_no_finitos_alpha1": inest1,
                 "colapsos_totales_poincare": int(sint[sint.cabeza == "poincare"].colapsos.sum()),
                 "colapsos_totales_poincare_recorte": int(sint[sint.cabeza == "poincare_recorte"].colapsos.sum()),
                 "a_favor": bool(borde_mayor and inest0 > inest1)}
    return T, veredicto


def oscilacion():
    """Exploratorio (no preregistrado): variabilidad de la exactitud de validación entre épocas consecutivas en la
    fase de búsqueda, últimas 10 épocas de las corridas de 40 (sintéticos) o 30 (CIFAR-100) épocas."""
    h = R.consultar("""SELECT j.tipo, c.cabeza, c.d, c.tasa, c.id, h.epoca, h.val_exactitud
                       FROM historial h JOIN corridas c ON c.id = h.corrida_id JOIN conjuntos j ON j.conjunto = c.conjunto
                       WHERE c.fase = 'busqueda'""")
    if h.empty:
        return pd.DataFrame()
    h = h.sort_values(["id", "epoca"])
    h["salto"] = h.groupby("id").val_exactitud.diff().abs()
    tope = h.groupby("id").epoca.transform("max")
    u = h[h.epoca > tope - 10]
    return (u.groupby(["tipo", "cabeza", "tasa"]).salto.agg(salto_medio="mean", salto_p90=lambda x: x.quantile(0.9))
            .reset_index())


def control_vs_recorte(D, cfg):
    """Exploratorio (no preregistrado): exactitud de euclidea_recorte menos poincare_recorte, pareada por semilla,
    promediada sobre alfa >= 0,75 (jerarquía alta) para cada d; IC 95 % bootstrap."""
    e = cfg["evaluacion"]
    S = D[(D.tipo == "sintetico") & (D.alpha >= 0.75)]
    p = S.pivot_table(index=["d", "semilla", "alpha"], columns="cabeza", values="delta_exactitud").reset_index()
    p["dif"] = p["euclidea_recorte"] - p["poincare_recorte"]
    filas = []
    for d, g in p.groupby("d"):
        x = g.groupby("semilla").dif.mean().values
        lo, hi = ic_bootstrap(x, e["bootstrap_remuestreos"], e["semilla_bootstrap"])
        filas.append(dict(d=d, n=len(x), diferencia=float(x.mean()), ic_inf=lo, ic_sup=hi))
    return pd.DataFrame(filas)


def resumen_por_cabeza(ev):
    return (ev.groupby(["tipo", "conjunto", "alpha", "delta_rel", "d", "cabeza"], dropna=False)
            .agg(exactitud=("prueba_exactitud", "mean"), exactitud_de=("prueba_exactitud", "std"),
                 f1=("prueba_f1_macro", "mean"), superclase=("prueba_exactitud_superclase", "mean"),
                 perdida_log=("prueba_perdida_log", "mean"), seg_ent=("seg_entrenamiento", "mean"),
                 seg_inf=("seg_inferencia", "mean"), tasa=("tasa", "first"), epocas=("epocas", "first"),
                 parametros=("parametros", "first"), n=("semilla", "count")).reset_index())


def ejecutar():
    cfg = cargar_config()
    log = registro("analisis")
    SALIDA.mkdir(parents=True, exist_ok=True)
    ev = corridas_evaluacion()
    log.info(f"{len(ev)} corridas de evaluación: " + ev.groupby("tipo").size().to_dict().__repr__())
    D = deltas(ev)
    C = contrastes(D, cfg)
    resumen_por_cabeza(ev).to_csv(SALIDA / "resumen_por_cabeza.csv", index=False)
    D.to_csv(SALIDA / "deltas_por_semilla.csv", index=False)
    C.to_csv(SALIDA / "contrastes.csv", index=False)
    out = {"n_corridas_evaluacion": ev.groupby("tipo").size().to_dict(),
           "contrastes_significativos": C.groupby(["tipo", "cabeza"]).significativo.sum().astype(int)
           .reset_index().to_dict("records")}
    if (ev.tipo == "sintetico").any():
        H1 = h1(D, cfg); H1.to_csv(SALIDA / "h1_spearman.csv", index=False)
        H2 = h2(D, cfg); H2.to_csv(SALIDA / "h2_dimension.csv", index=False)
        T3, v3 = h3(ev); T3.to_csv(SALIDA / "h3_estabilidad.csv", index=False)
        CV = control_vs_recorte(D, cfg); CV.to_csv(SALIDA / "control_vs_recorte_exploratorio.csv", index=False)
        out.update(h1=H1.to_dict("records"), h2=H2.to_dict("records"), h3=v3,
                   control_vs_recorte_exploratorio=CV.to_dict("records"),
                   correlacion_delta_exactitud_f1=float(np.corrcoef(D.delta_exactitud, D.delta_f1_macro)[0, 1]))
        log.info("H1:\n" + H1.to_string(index=False))
        log.info("H2:\n" + H2.to_string(index=False))
        log.info(f"H3: {v3}")
    else:
        T3, _ = h3(ev); T3.to_csv(SALIDA / "h3_estabilidad.csv", index=False)
    O = oscilacion(); O.to_csv(SALIDA / "oscilacion_exploratoria.csv", index=False)
    guardar_json(out, SALIDA / "resumen.json")
    log.info("contrastes:\n" + C[["tipo", "alpha", "d", "cabeza", "delta_media", "ic_inf", "ic_sup", "p_holm",
                                   "delta_log_media"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ejecutar()
