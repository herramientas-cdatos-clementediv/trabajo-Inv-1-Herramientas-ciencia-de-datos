"""Estilo común de las figuras (solo visualización; no participa en ningún cálculo)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.comun.base import FIGURAS

TINTA, GRIS = "#1F2430", "#5A6070"
COLOR = {"euclidea": "#5A6070", "euclidea_recorte": "#8FA36B", "poincare": "#C4622D", "poincare_recorte": "#2E5AAC",
         "logistica": "#9A7BB5", "mayoritaria": "#B9BDC7"}
NOMBRE = {"euclidea": "Euclídea", "euclidea_recorte": "Euclídea + recorte (control)", "poincare": "Poincaré",
          "poincare_recorte": "Poincaré + recorte", "logistica": "Regresión logística", "mayoritaria": "Clase mayoritaria"}


def dec(x, n=3):
    """Número con coma decimal para textos de figuras."""
    return f"{x:.{n}f}".replace(".", ",")


def aplicar_estilo():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "mathtext.fontset": "dejavusans", "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#DDE0E6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titlesize": 10.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.edgecolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS,
    })


def guardar(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURAS / f"{nombre}.{ext}", bbox_inches="tight", dpi=170)
    plt.close(fig)
