"""Estilo común de las figuras (solo para visualizar; no participa en ningún cálculo de la red)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.comun.base import FIGURAS

COLOR_CLASE = {0: "#2E5AAC", 1: "#D9822B"}
COLOR_MODELO = {"e1_propio": "#2E5AAC", "e3_sklearn": "#D9822B", "baseline": "#8A8F9C"}
NOMBRE_MODELO = {"e1_propio": "E1 · MLP propio", "e3_sklearn": "E3 · MLPClassifier", "baseline": "Baseline mayoritario"}


def aplicar_estilo():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#DDE0E6", "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 11,
        "axes.edgecolor": "#5A6070", "xtick.color": "#5A6070", "ytick.color": "#5A6070",
    })


def guardar_figura(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGURAS / f"{nombre}.{ext}", bbox_inches="tight", dpi=160)
    plt.close(fig)
