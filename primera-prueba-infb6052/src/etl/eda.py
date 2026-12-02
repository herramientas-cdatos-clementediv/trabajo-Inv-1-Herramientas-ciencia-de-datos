"""E2 · Exploración (EDA) de Banknote sobre la partición de entrenamiento, sin escalar.

Se explora solo train para que ninguna decisión se apoye en validación o prueba. La distribución de clases
se muestra para las tres particiones (es un control de la estratificación, no una decisión de modelado).

Uso: python -m src.etl.eda
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comun.base import FIGURAS, PROCESADOS, RESULTADOS, cargar_config, guardar_json, registro
from src.comun.estilo import COLOR_CLASE, aplicar_estilo, guardar_figura


def ejecutar():
    cfg = cargar_config()
    log = registro("e2_eda")
    aplicar_estilo()
    carac = cfg["datos"]["caracteristicas"]
    df = pd.read_csv(PROCESADOS / "todos_sin_escalar.csv")
    tr = df[df.particion == "train"]
    salida = RESULTADOS / "etl"

    # resumen descriptivo de train
    desc = tr[carac].describe().T
    desc["mediana"] = tr[carac].median()
    q1, q3 = tr[carac].quantile(0.25), tr[carac].quantile(0.75)
    iqr = q3 - q1
    atipicos = ((tr[carac] < q1 - 1.5 * iqr) | (tr[carac] > q3 + 1.5 * iqr)).sum()
    desc["atipicos_iqr"] = atipicos
    desc.to_csv(salida / "descriptivos_train.csv")
    corr = tr[carac].corr()
    corr.to_csv(salida / "correlacion_train.csv")
    guardar_json({"atipicos_iqr_1_5": atipicos.to_dict(), "n_train": len(tr),
                  "nota": "unidades no informadas en la ficha: variables derivadas de wavelets, adimensionales a efectos del análisis"},
                 salida / "eda_resumen.json")

    # 1. distribución de clase por partición
    fig, ax = plt.subplots(figsize=(6, 3.4))
    tabla = df.groupby(["particion", "clase"]).size().unstack().loc[["train", "val", "test"]]
    x = np.arange(3)
    for k, c in enumerate(tabla.columns):
        barras = ax.bar(x + (k - 0.5) * 0.38, tabla[c], width=0.36, color=COLOR_CLASE[c], label=f"clase {c}")
        ax.bar_label(barras, fontsize=8, padding=2)
    ax.set_xticks(x, ["entrenamiento", "validación", "prueba"])
    ax.set_ylabel("registros")
    ax.set_title("Distribución de clase por partición (estratificada)")
    ax.legend(frameon=False)
    guardar_figura(fig, "e2_distribucion_clase")

    # 2. distribución de cada característica por clase (train)
    fig, ejes = plt.subplots(1, 4, figsize=(12, 3.0))
    for e, c in zip(ejes, carac):
        bins = np.histogram_bin_edges(tr[c], bins=30)
        for k in (0, 1):
            e.hist(tr.loc[tr.clase == k, c], bins=bins, alpha=0.6, color=COLOR_CLASE[k], label=f"clase {k}")
        e.set_title(c)
        e.set_xlabel("valor (sin unidad informada)")
    ejes[0].set_ylabel("registros")
    ejes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Distribución de cada característica por clase (entrenamiento)", y=1.03)
    guardar_figura(fig, "e2_histogramas_por_clase")

    # 3. relaciones entre pares de variables (train)
    n = len(carac)
    fig, ejes = plt.subplots(n, n, figsize=(9, 9))
    for i, ci in enumerate(carac):
        for j, cj in enumerate(carac):
            e = ejes[i, j]
            if i == j:
                for k in (0, 1):
                    e.hist(tr.loc[tr.clase == k, ci], bins=25, alpha=0.6, color=COLOR_CLASE[k])
            elif i > j:
                for k in (0, 1):
                    s = tr[tr.clase == k]
                    e.scatter(s[cj], s[ci], s=5, alpha=0.5, color=COLOR_CLASE[k], label=f"clase {k}")
            else:
                e.text(0.5, 0.5, f"r = {corr.loc[ci, cj]:.2f}", ha="center", va="center", fontsize=11,
                       transform=e.transAxes)
                e.axis("off")
                continue
            if i == n - 1:
                e.set_xlabel(cj)
            if j == 0:
                e.set_ylabel(ci)
            e.tick_params(labelsize=7)
    ejes[1, 0].legend(frameon=False, fontsize=8, markerscale=2)
    fig.suptitle("Relaciones entre pares (entrenamiento); arriba: correlación lineal de Pearson", y=0.995)
    guardar_figura(fig, "e2_pares_y_correlacion")

    # 4. posibles atípicos
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.boxplot([tr[c] for c in carac], tick_labels=carac, whis=1.5, flierprops={"markersize": 3})
    for k, c in enumerate(carac, start=1):
        ax.text(k, ax.get_ylim()[1] * 0.95, f"{int(atipicos[c])} atípicos", ha="center", fontsize=8)
    ax.set_ylabel("valor (sin unidad informada)")
    ax.set_title("Posibles atípicos (regla 1,5·IQR, entrenamiento)")
    guardar_figura(fig, "e2_atipicos")
    log.info(f"EDA sobre {len(tr)} registros de train; atípicos por IQR: {atipicos.to_dict()}")


if __name__ == "__main__":
    ejecutar()
