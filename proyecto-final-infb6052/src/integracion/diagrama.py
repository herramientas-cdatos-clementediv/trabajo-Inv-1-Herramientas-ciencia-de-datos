"""Diagrama de la arquitectura implementada: cada caja nombra el módulo real que cumple ese rol.
Uso: python -m src.integracion.diagrama"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.comun.estilo import aplicar_estilo, guardar

TINTA, AZUL, AMBAR, VERDE, GRIS = "#1F2430", "#2E5AAC", "#C4622D", "#5C7A3A", "#8A8F9C"


def caja(ax, x, y, w, h, titulo, detalle, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc="white", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.17, titulo, ha="center", va="top", fontsize=8.6, fontweight="bold", color=TINTA)
    ax.text(x + w / 2, y + h - 0.42, detalle, ha="center", va="top", fontsize=6.9, color="#454A57", linespacing=1.3)


def flecha(ax, a, b, texto=None, desplaz=0.08):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=GRIS, lw=1.2))
    if texto:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + desplaz, texto, ha="center", fontsize=6.4, color=GRIS)


def generar():
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(13, 5.4))
    w, h = 2.25, 1.12
    # fila superior: datos
    caja(ax, 0.0, 3.4, w, h, "Fuentes", "Generador sintético (α, σ)\nCIFAR-100 oficial (.tar.gz)\nconfiguracion/config.json", VERDE)
    caja(ax, 2.7, 3.4, w, h, "ETL", "src/etl/sintetico.py\nsrc/etl/cifar100.py\nvalida · particiona · estandariza\nHOG (scikit-image)", AZUL)
    caja(ax, 5.4, 3.4, w, h, "Persistencia de datos", "datos/procesados/*.npz\ndatos/particiones/*.json\n(IDs + SHA-256)", AZUL)
    caja(ax, 8.1, 3.4, w, h, "Caracterización", "src/etl/delta.py (δ_rel)\nsrc/analisis/eda.py\nfiguras y calidad", AZUL)
    # fila media: modelos
    caja(ax, 0.0, 1.55, w, h, "Geometría", "src/geometria/poincare.py\nexp₀, log₀, ⊕, recorte\n+ derivadas a mano", AMBAR)
    caja(ax, 2.7, 1.55, w, h, "Modelo", "src/modelos/red.py\nMLP → v ∈ ℝ^d → 4 cabezas\n(dK + K parámetros) · Adam", AMBAR)
    caja(ax, 5.4, 1.55, w, h, "Protocolo", "src/experimentos/protocolo.py\nbúsqueda (validación) →\nselección → evaluación (prueba)", AMBAR)
    caja(ax, 8.1, 1.55, w, h, "Registro", "src/integracion/registro_sqlite.py\ndatos/registro/corridas.db\nconjuntos · corridas · historial", AMBAR)
    # fila inferior: salidas
    caja(ax, 5.4, -0.3, w, h, "Análisis", "src/analisis/estadistica.py\nΔ pareada · bootstrap\nWilcoxon + Holm · Spearman", "#7A4E9A")
    caja(ax, 8.1, -0.3, w, h, "Salidas", "resultados/analisis/*.csv\nresultados/figuras/\nsrc/informe/macros.py → PDF", "#7A4E9A")
    caja(ax, 10.8, 1.55, w, h, "Pruebas", "tests/ (unittest)\npropiedades · diferencias\nfinitas · ETL · SQLite", GRIS)
    caja(ax, 10.8, 3.4, w, h, "Orquestación", "ejecutar_todo.py\nlogs en evidencias/logs/\nentorno en evidencias/", GRIS)
    y1, y2 = 3.4 + h / 2, 1.55 + h / 2
    flecha(ax, (w, y1), (2.7, y1)); flecha(ax, (2.7 + w, y1), (5.4, y1)); flecha(ax, (5.4 + w, y1), (8.1, y1))
    flecha(ax, (w, y2), (2.7, y2)); flecha(ax, (2.7 + w, y2), (5.4, y2))
    flecha(ax, (5.4 + w, y2), (8.1, y2))
    flecha(ax, (5.4 + w / 2, 3.4), (5.4 + w / 2, 1.55 + h), "npz por conjunto", desplaz=0.0)
    flecha(ax, (8.1 + w / 2, 1.55), (8.1 + w / 2, -0.3 + h))
    flecha(ax, (8.1 + 0.3, 1.55), (5.4 + w - 0.2, -0.3 + h))
    flecha(ax, (5.4 + w, -0.3 + h / 2), (8.1, -0.3 + h / 2))
    flecha(ax, (8.1 + w / 2, 3.4), (8.1 + w / 2, 1.55 + h), "δ_rel por conjunto", desplaz=0.0)
    ax.text(0.0, -0.35, "Flechas: flujo de datos entre módulos. Verde: fuentes; azul: datos; ámbar: modelado y registro; violeta: análisis y salidas; gris: transversal.", fontsize=7.5, color=GRIS)
    ax.set_xlim(-0.2, 13.3); ax.set_ylim(-0.5, 4.7); ax.axis("off")
    guardar(fig, "arquitectura")


if __name__ == "__main__":
    generar()
