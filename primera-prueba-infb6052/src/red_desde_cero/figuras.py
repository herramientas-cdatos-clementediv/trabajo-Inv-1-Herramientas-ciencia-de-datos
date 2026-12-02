"""E1 · Figuras a partir de los archivos de resultados (Matplotlib solo visualiza; no calcula la red)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comun.base import RESULTADOS, leer_json
from src.comun.estilo import COLOR_CLASE, aplicar_estilo, guardar_figura

E1 = RESULTADOS / "e1"


def matriz(ax, m, titulo):
    M = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{M[i, j]}", ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "#1F2430", fontsize=10)
    ax.set_xticks([0, 1], ["pred. 0", "pred. 1"]); ax.set_yticks([0, 1], ["real 0", "real 1"])
    ax.grid(False); ax.set_title(titulo)


def generar():
    aplicar_estilo()
    hist = pd.read_csv(E1 / "historia.csv")
    cfg = leer_json(E1 / "config_final.json")
    met = leer_json(E1 / "metricas.json")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(hist.epoca, hist.perdida_train, color=COLOR_CLASE[0], lw=1.8, label="entrenamiento")
    ax.plot(hist.epoca, hist.perdida_val, color=COLOR_CLASE[1], lw=1.8, label="validación")
    ax.axvline(cfg["mejor_epoca"], color="#5A6070", ls="--", lw=1)
    ax.text(cfg["mejor_epoca"], ax.get_ylim()[1] * 0.9, f" época elegida: {cfg['mejor_epoca']}", fontsize=8, color="#5A6070")
    ax.set_yscale("log"); ax.set_xlabel("época"); ax.set_ylabel("BCE media (escala log)")
    ax.set_title(f"E1 · Pérdida por época (h = {cfg['h']}, η = {cfg['eta']})")
    ax.legend(frameon=False)
    guardar_figura(fig, "e1_curva_perdida")

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(hist.epoca, hist.norma_W1, color=COLOR_CLASE[0], lw=1.8, label=r"$\|W^{(1)}\|_F$")
    ax.plot(hist.epoca, hist.norma_W2, color=COLOR_CLASE[1], lw=1.8, label=r"$\|W^{(2)}\|$")
    ax.axvline(cfg["mejor_epoca"], color="#5A6070", ls="--", lw=1)
    ax.set_xlabel("época"); ax.set_ylabel("norma de los pesos")
    ax.set_title("E1 · Evolución de la norma de los pesos")
    ax.legend(frameon=False)
    guardar_figura(fig, "e1_evolucion_pesos")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    matriz(ax, met["prueba"], "E1 · Matriz de confusión (prueba)")
    guardar_figura(fig, "e1_matriz_confusion")

    pt = pd.read_csv(E1 / "predicciones_test.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.linspace(0, 1, 41)
    for k in (0, 1):
        ax.hist(pt.loc[pt.y == k, "p"], bins=bins, alpha=0.7, color=COLOR_CLASE[k], label=f"clase real {k}")
    ax.axvline(cfg["umbral"], color="#1F2430", ls="--", lw=1)
    ax.set_yscale("log"); ax.set_xlabel(r"probabilidad estimada $p(x)$"); ax.set_ylabel("registros (escala log)")
    ax.set_title(f"E1 · Probabilidades en prueba y umbral τ = {cfg['umbral']}")
    ax.legend(frameon=False)
    guardar_figura(fig, "e1_probabilidades_prueba")

    sel = pd.read_csv(E1 / "seleccion.csv")
    T = sel.pivot(index="h", columns="eta", values="perdida_val")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    im = ax.imshow(T.values, cmap="Blues_r")
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            ax.text(j, i, f"{T.values[i, j]:.4f}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if (T.index[i] == cfg["h"] and T.columns[j] == cfg["eta"]) else "normal")
    ax.set_xticks(range(T.shape[1]), [str(c) for c in T.columns]); ax.set_yticks(range(T.shape[0]), T.index)
    ax.set_xlabel("tasa de aprendizaje η"); ax.set_ylabel("neuronas ocultas h"); ax.grid(False)
    ax.set_title("E1 · BCE de validación por configuración")
    fig.colorbar(im, ax=ax, fraction=0.046)
    guardar_figura(fig, "e1_seleccion_validacion")


if __name__ == "__main__":
    generar()
