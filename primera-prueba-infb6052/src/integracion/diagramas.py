"""E4 · Diagramas propios: arquitectura libre implementada y arquitectura comercial equivalente por roles.

Uso: python -m src.integracion.diagramas
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.comun.estilo import guardar_figura

TINTA, AZUL, AMBAR, GRIS = "#1F2430", "#2E5AAC", "#D9822B", "#8A8F9C"


def caja(ax, x, y, w, h, titulo, detalle, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h * 0.66, titulo, ha="center", va="center", fontsize=9, fontweight="bold", color=TINTA)
    ax.text(x + w / 2, y + h * 0.3, detalle, ha="center", va="center", fontsize=7.2, color="#4A4F5C", linespacing=1.25)


def flecha(ax, x0, y0, x1, y1, texto=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=GRIS, lw=1.3))
    if texto:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.09, texto, ha="center", fontsize=6.8, color=GRIS)


def fila(ax, y, etapas, color, rotulo):
    w, h, gap = 1.62, 0.78, 0.33
    ax.text(-0.15, y + h / 2, rotulo, ha="right", va="center", fontsize=9, fontweight="bold", color=color, rotation=90)
    for k, (t, d) in enumerate(etapas):
        x = k * (w + gap)
        caja(ax, x, y, w, h, t, d, color)
        if k:
            flecha(ax, x - gap + 0.02, y + h / 2, x - 0.02, y + h / 2)
    return w, h, gap


def generar():
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    libre = [("Fuente", "UCI 267 (zip oficial)\nCC BY 4.0, DOI"),
             ("Ingesta y ETL", "src/etl/etl.py\nvalida · IDs · partición\nescalado con train"),
             ("Modelos", "src/red_desde_cero (E1)\nsrc/comparacion (E3)\npredicciones CSV"),
             ("Validación", "src/integracion/pipeline.py\nesquema · IDs · etiquetas\np ∈ [0, 1]"),
             ("Persistencia", "SQLite\nobservaciones · predicciones\ncargas (registro)"),
             ("Consulta y reporte", "SQL de métricas y errores\nMarkdown + PNG\nlogs en evidencias/")]
    comercial = [("Fuente", "UCI 267 (zip oficial)"),
                 ("Ingesta y ETL", "Azure Data Factory\n(pipelines ETL/ELT)\n+ Blob Storage de aterrizaje"),
                 ("Modelos", "mismos scripts Python\n(su ejecución no la\ncubre este diseño)"),
                 ("Validación", "reglas como actividades\nde los pipelines de ADF\n(diseño, sin ejecutar)"),
                 ("Persistencia", "Azure SQL Database\n(PaaS administrado)"),
                 ("Reporte", "Power BI\n(Desktop / servicio)")]
    fila(ax, 2.0, libre, AZUL, "LIBRE · implementado")
    w, h, gap = fila(ax, 0.4, comercial, AMBAR, "COMERCIAL · diseño")
    for k in range(6):
        x = k * (w + gap) + w / 2
        ax.plot([x, x], [0.4 + h + 0.03, 2.0 - 0.03], ls=":", color="#C9CDD6", lw=1)
    ax.text(0, 3.05, "Arquitectura libre ejecutada (arriba) y equivalente comercial por roles (abajo); las líneas punteadas unen roles equivalentes",
            fontsize=9, color=TINTA)
    ax.set_xlim(-0.45, 6 * (w + gap)); ax.set_ylim(0.25, 3.2); ax.axis("off")
    guardar_figura(fig, "e4_arquitecturas")


if __name__ == "__main__":
    generar()
