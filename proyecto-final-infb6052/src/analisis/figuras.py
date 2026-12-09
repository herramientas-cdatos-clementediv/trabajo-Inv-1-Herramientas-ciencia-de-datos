"""Figuras de resultados, generadas desde resultados/analisis/ y la base SQLite. Uso: python -m src.analisis.figuras"""
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from src.comun.base import RESULTADOS
from src.comun.estilo import COLOR, GRIS, NOMBRE, TINTA, aplicar_estilo, guardar
from src.integracion import registro_sqlite as R

A = RESULTADOS / "analisis"
CABEZAS = ["euclidea", "euclidea_recorte", "poincare", "poincare_recorte"]
COMP = ["euclidea_recorte", "poincare", "poincare_recorte"]


def delta_vs_drel(C):
    S = C[C.tipo == "sintetico"]
    dims = sorted(S.d.unique())
    fig, ejes = plt.subplots(1, len(dims), figsize=(12, 3.5), sharey=True)
    for ax, d in zip(ejes, dims):
        for k, cab in enumerate(COMP):
            g = S[(S.d == d) & (S.cabeza == cab)].sort_values("delta_rel")
            x = g.delta_rel + (k - 1) * 0.006
            ax.errorbar(x, g.delta_media, yerr=[g.delta_media - g.ic_inf, g.ic_sup - g.delta_media], fmt="o-",
                        ms=3.5, lw=1.3, capsize=2, color=COLOR[cab], label=NOMBRE[cab])
            sig = g[g.significativo]
            ax.scatter(sig.delta_rel + (k - 1) * 0.006, sig.delta_media, s=46, facecolors="none", edgecolors=COLOR[cab], lw=1.1)
        ax.axhline(0, color=GRIS, lw=0.9)
        ax.set_title(f"d = {d}", color=TINTA); ax.set_xlabel("δ_rel de los centroides (más jerarquía →)")
        ax.invert_xaxis()
    ejes[0].set_ylabel("Δ exactitud en prueba vs. euclídea")
    ejes[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.text(0.01, -0.02, "Media de 20 semillas con IC 95 % bootstrap. Círculo vacío: significativo tras Holm (84 contrastes).",
             fontsize=8, color=GRIS)
    guardar(fig, "res_delta_vs_drel")


def exactitud_por_cabeza(Rz, base):
    S = Rz[Rz.tipo == "sintetico"]
    dims = sorted(S.d.unique())
    fig, ejes = plt.subplots(1, len(dims), figsize=(12, 3.5), sharey=True)
    for ax, d in zip(ejes, dims):
        for cab in CABEZAS:
            g = S[(S.d == d) & (S.cabeza == cab)].sort_values("delta_rel")
            ax.plot(g.delta_rel, g.exactitud, "o-", ms=3, color=COLOR[cab], label=NOMBRE[cab])
            ax.fill_between(g.delta_rel, g.exactitud - g.exactitud_de, g.exactitud + g.exactitud_de, color=COLOR[cab], alpha=0.12)
        b = base[(base.tipo == "sintetico") & (base.cabeza == "logistica")].sort_values("delta_rel")
        ax.plot(b.delta_rel, b.prueba_exactitud, ls="--", color=COLOR["logistica"], lw=1.2, label=NOMBRE["logistica"])
        ax.axhline(1 / 27, color=COLOR["mayoritaria"], ls=":", lw=1.2, label="Clase mayoritaria (1/27)")
        ax.set_title(f"d = {d}", color=TINTA); ax.set_xlabel("δ_rel (más jerarquía →)"); ax.invert_xaxis()
        ax.set_ylim(0, 1)
    ejes[0].set_ylabel("exactitud en prueba (media ± DE)")
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    guardar(fig, "res_exactitud_sintetico")


def estabilidad(T3):
    S = T3[T3.tipo == "sintetico"]
    dims = sorted(S.d.unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    marcas = dict(zip(dims, ["o", "s", "^", "D"]))
    for cab in ["poincare", "poincare_recorte"]:
        for d in dims:
            g = S[(S.cabeza == cab) & (S.d == d)].sort_values("delta_rel")
            a.plot(g.delta_rel, g.frac_borde, marker=marcas[d], ms=3.5, lw=1, color=COLOR[cab],
                   label=f"{NOMBRE[cab]}, d = {d}")
            b.plot(g.delta_rel, g.norma_media, marker=marcas[d], ms=3.5, lw=1, color=COLOR[cab])
    for ax in (a, b):
        ax.invert_xaxis(); ax.set_xlabel("δ_rel (más jerarquía →)")
    a.set_ylabel("fracción de puntos de prueba con ‖x‖ > 0,99"); a.set_title("Puntos pegados al borde", loc="left")
    b.set_ylabel("norma media en la bola"); b.set_title("Norma de las representaciones", loc="left")
    b.axhline(np.tanh(1), color=GRIS, ls=":", lw=1); b.text(0.46, np.tanh(1) + 0.01, "tanh 1 ≈ 0,76 (tope con recorte)", fontsize=7.5, color=GRIS)
    a.legend(frameon=False, fontsize=6.5, ncol=2)
    guardar(fig, "res_estabilidad")


def cifar(C, Rz, base):
    Cc, Rc = C[C.tipo == "cifar100"], Rz[Rz.tipo == "cifar100"]
    if Cc.empty:
        return
    dims = sorted(Rc.d.unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.2
    for k, cab in enumerate(CABEZAS):
        g = Rc[Rc.cabeza == cab].sort_values("d")
        a.bar(np.arange(len(dims)) + (k - 1.5) * w, g.exactitud, w, yerr=g.exactitud_de, capsize=2, color=COLOR[cab], label=NOMBRE[cab])
    lg = base[(base.tipo == "cifar100") & (base.cabeza == "logistica")]
    if not lg.empty:
        a.axhline(lg.prueba_exactitud.item(), color=COLOR["logistica"], ls="--", lw=1.2, label=NOMBRE["logistica"])
    a.axhline(0.01, color=COLOR["mayoritaria"], ls=":", lw=1.2, label="Clase mayoritaria (1/100)")
    a.set_xticks(range(len(dims)), [f"d = {d}" for d in dims]); a.set_ylabel("exactitud en prueba (media ± DE, 10 semillas)")
    a.set_title("CIFAR-100 (HOG): exactitud por cabeza", loc="left")
    a.legend(frameon=False, fontsize=7, loc="upper left", ncol=2); a.set_ylim(0, 0.31)
    for k, cab in enumerate(COMP):
        g = Cc[Cc.cabeza == cab].sort_values("d")
        x = np.arange(len(dims)) + (k - 1) * 0.22
        b.errorbar(x, g.delta_media, yerr=[g.delta_media - g.ic_inf, g.ic_sup - g.delta_media], fmt="o", ms=4,
                   capsize=3, color=COLOR[cab], label=NOMBRE[cab])
        sig = g[g.significativo]
        b.scatter(x[g.significativo.values], sig.delta_media, s=130, facecolors="none", edgecolors=COLOR[cab], lw=1.2)
    b.axhline(0, color=GRIS, lw=0.9)
    b.set_xticks(range(len(dims)), [f"d = {d}" for d in dims]); b.set_ylabel("Δ exactitud vs. euclídea")
    b.set_title("Δ pareada (IC 95 % bootstrap; círculo vacío: significativo tras Holm)", loc="left", fontsize=9.5)
    b.legend(frameon=False, fontsize=7, loc="lower left")
    guardar(fig, "res_cifar100")


def tiempos(Rz):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, tipo, titulo in zip(ejes, ["sintetico", "cifar100"], ["Sintéticos (4 860 ejemplos de entrenamiento)",
                                                                    "CIFAR-100 HOG (40 000 ejemplos de entrenamiento)"]):
        g = Rz[Rz.tipo == tipo]
        if g.empty:
            ax.axis("off"); continue
        g = g.assign(seg_por_epoca=g.seg_ent / g.epocas)
        t = g.groupby("cabeza")[["seg_por_epoca", "seg_inf"]].mean().reindex(CABEZAS)
        x = np.arange(len(CABEZAS))
        ax.bar(x - 0.2, t.seg_por_epoca, 0.4, color=[COLOR[c] for c in CABEZAS], label="entrenamiento por época")
        ax.bar(x + 0.2, t.seg_inf, 0.4, color=[COLOR[c] for c in CABEZAS], alpha=0.45, hatch="//", label="inferencia en prueba")
        ax.set_xticks(x, ["Euclídea", "Euc. + recorte", "Poincaré", "Poinc. + recorte"], fontsize=8)
        ax.set_ylabel("segundos (media sobre d y semillas)"); ax.set_title(titulo, loc="left", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5)
    guardar(fig, "res_tiempos")


def curvas_busqueda():
    h = R.consultar("""SELECT c.conjunto, c.d, c.cabeza, c.tasa, h.epoca, AVG(h.val_exactitud) AS acc
                       FROM historial h JOIN corridas c ON c.id = h.corrida_id
                       WHERE c.fase='busqueda' AND c.conjunto IN ('sintetico_a1.000', 'sintetico_a0.000') AND c.d = 4
                       GROUP BY c.conjunto, c.d, c.cabeza, c.tasa, h.epoca""")
    if h.empty:
        return
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for ax, (conj, tit) in zip(ejes, [("sintetico_a0.000", "α = 0 (cuadrícula), d = 4"), ("sintetico_a1.000", "α = 1 (árbol), d = 4")]):
        for cab in CABEZAS:
            for tasa, ls in zip([0.001, 0.003, 0.01], [":", "--", "-"]):
                g = h[(h.conjunto == conj) & (h.cabeza == cab) & np.isclose(h.tasa, tasa)].sort_values("epoca")
                ax.plot(g.epoca, g.acc, ls=ls, lw=1, color=COLOR[cab], label=f"{NOMBRE[cab]}" if tasa == 0.01 else None)
        ax.set_title(tit, loc="left"); ax.set_xlabel("época")
    ejes[0].set_ylabel("exactitud de validación (media de 2 semillas)")
    ejes[0].legend(frameon=False, fontsize=7)
    fig.text(0.01, -0.02, "Línea continua: tasa 1e-2; discontinua: 3e-3; punteada: 1e-3. Solo validación (fase de búsqueda).",
             fontsize=8, color=GRIS)
    guardar(fig, "res_curvas_busqueda")


def ejecutar():
    aplicar_estilo()
    C = pd.read_csv(A / "contrastes.csv")
    Rz = pd.read_csv(A / "resumen_por_cabeza.csv")
    T3 = pd.read_csv(A / "h3_estabilidad.csv")
    base = R.consultar("""SELECT c.*, j.tipo, j.delta_rel_centroides AS delta_rel FROM corridas c
                          JOIN conjuntos j ON j.conjunto = c.conjunto WHERE c.fase = 'baseline'""")
    if (C.tipo == "sintetico").any():
        delta_vs_drel(C); exactitud_por_cabeza(Rz, base); estabilidad(T3); curvas_busqueda()
    cifar(C, Rz, base)
    tiempos(Rz)
    print("figuras de resultados generadas")


if __name__ == "__main__":
    ejecutar()
