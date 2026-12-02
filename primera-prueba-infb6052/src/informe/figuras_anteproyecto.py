"""Figuras propias del anteproyecto: flujo técnico propuesto y cronograma en semanas relativas.

Uso: python -m src.informe.figuras_anteproyecto
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.comun.base import RAIZ

SALIDA = RAIZ / "informes" / "fuente_informe" / "figs_anteproyecto"
TINTA, AZUL, AMBAR, GRIS, VERDE = "#1F2430", "#2E5AAC", "#D9822B", "#8A8F9C", "#3B7F5B"


def caja(ax, x, y, w, h, titulo, detalle, color, etiqueta=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc="white", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h * 0.72, titulo, ha="center", va="center", fontsize=8.6, fontweight="bold", color=TINTA)
    ax.text(x + w / 2, y + h * 0.33, detalle, ha="center", va="center", fontsize=6.9, color="#4A4F5C", linespacing=1.25)
    if etiqueta:
        ax.text(x + w - 0.04, y + h + 0.05, etiqueta, ha="right", va="bottom", fontsize=7, color=color, fontweight="bold")


def flujo():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(11.5, 3.9))
    etapas = [("Adquisición", "generador sintético\n(semilla, α)\nCIFAR-100 oficial", "E2"),
              ("ETL y calidad", "IDs, manifiesto,\nvalidación, δ_rel\npor conjunto", "E2"),
              ("Exploración", "centroides, distancias,\nbalance de clases\n(solo train)", "E2"),
              ("Particiones", "60/20/20 estratificada\n(sintéticos)\n40k/10k/10k (CIFAR)", "E2"),
              ("Modelos", "mismo extractor;\ncabeza euclídea\no de Poincaré", "E1·E3"),
              ("Métricas", "accuracy, F1 macro,\nsuperclase, pérdida log,\nΔ pareada, normas", "E3"),
              ("Entrega", "SQLite de corridas,\nreporte y figuras,\nGitHub + informe", "E4")]
    w, h, gap = 1.42, 1.05, 0.22
    for k, (t, d, e) in enumerate(etapas):
        x = k * (w + gap)
        caja(ax, x, 1.0, w, h, t, d, AZUL if e != "E4" else VERDE, e)
        if k:
            ax.add_patch(FancyArrowPatch((x - gap + 0.02, 1.0 + h / 2), (x - 0.02, 1.0 + h / 2), arrowstyle="-|>",
                                         mutation_scale=10, color=GRIS, lw=1.2))
    ax.text(0, 0.62, "Verificación transversal (de E1): pruebas de propiedades de Möbius, exp₀/log₀ y diferencias finitas "
                     "de la cabeza hiperbólica antes de cualquier experimento.", fontsize=8, color=AMBAR)
    ax.text(0, 0.32, "Registro transversal (de E2–E4): semillas, versiones, comandos y logs en evidencias/; "
                     "la prueba se consulta una vez por configuración fijada con validación.", fontsize=8, color=GRIS)
    ax.text(0, 2.35, "Flujo técnico propuesto y ejercicio de la Primera Prueba que reutiliza cada etapa", fontsize=9.5, color=TINTA)
    ax.set_xlim(-0.05, 7 * (w + gap)); ax.set_ylim(0.2, 2.5); ax.axis("off")
    fig.savefig(SALIDA / "flujo_tecnico.pdf", bbox_inches="tight"); fig.savefig(SALIDA / "flujo_tecnico.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


def gantt():
    tareas = [("A", "A1 Cabeza de Poincaré en NumPy + pruebas", 1, 2),
              ("A", "A2 Generador sintético + δ_rel + tests", 2, 3),
              ("B", "B1 Protocolo y búsqueda de hiperparámetros", 3, 4),
              ("B", "B2 Barrido sintético (≥10 semillas)", 4, 6),
              ("C", "C1 ETL CIFAR-100 + características", 5, 6),
              ("C", "C2 Experimentos CIFAR-100", 6, 8),
              ("D", "D1 SQLite de corridas + análisis", 7, 9),
              ("D", "D2 Informe, figuras y defensa", 9, 10)]
    colores = {"A": AZUL, "B": AMBAR, "C": VERDE, "D": "#6B4FA0"}
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    n = len(tareas)
    for k, (g, t, a, b) in enumerate(tareas):
        y = n - 1 - k
        ax.barh(y, b - a + 1, left=a - 0.5, height=0.6, color=colores[g])
        ax.text(0.3, y, t, ha="right", va="center", fontsize=8.5, color=TINTA)
    for s, lab in ((3.5, "hito: implementación verificada"), (6.5, "hito: resultados sintéticos"), (10.5, "entrega")):
        ax.axvline(s, color=TINTA, ls=(0, (4, 3)), lw=1)
        ax.text(s, n - 0.35, lab, ha="center", fontsize=7, color=TINTA, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(0.5, 11); ax.set_ylim(-0.7, n + 0.2)
    ax.set_xticks(range(1, 11)); ax.set_yticks([]); ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel("semana relativa (sin fechas oficiales del curso)", fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color="#DDE0E6", lw=0.6); ax.set_axisbelow(True)
    fig.savefig(SALIDA / "cronograma.pdf", bbox_inches="tight"); fig.savefig(SALIDA / "cronograma.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    flujo()
    gantt()
