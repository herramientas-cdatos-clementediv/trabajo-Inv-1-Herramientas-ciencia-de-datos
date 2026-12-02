"""Resume resultados_sintetico.csv: tabla por escenario y figura de la diferencia de exactitud frente a delta_rel."""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "data/piloto"
FIG = sys.argv[2] if len(sys.argv) > 2 else RES
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm", "svg.fonttype": "path"})
INK, MUTED, LINE, BLUE, ORANGE = "#1F2430", "#5A6070", "#C9CDD6", "#2E5AAC", "#B8601C"

filas = list(csv.DictReader(open(os.path.join(RES, "resultados_sintetico.csv"))))
deltas = {d["alpha"]: d["delta_rel"] for d in json.load(open(os.path.join(RES, "delta_rel.json")))}
for f in filas:
    for k in ("alpha", "exactitud", "exactitud_superclase", "norma_media", "frac_norma_sobre_0_99", "segundos"):
        f[k] = float(f[k])
    for k in ("d", "semilla", "parametros", "parametros_cabeza", "lotes_no_finitos"):
        f[k] = int(f[k])

alphas = sorted({f["alpha"] for f in filas}); dims = sorted({f["d"] for f in filas})
cabezas = ["euclidea", "poincare", "poincare_clip"]
def sel(al, d, cab, k):
    return np.array([f[k] for f in sorted(filas, key=lambda f: f["semilla"]) if f["alpha"] == al and f["d"] == d and f["cabeza"] == cab])

resumen = []
for al in alphas:
    for d in dims:
        e = sel(al, d, "euclidea", "exactitud")
        r = dict(alpha=al, delta_rel=deltas[al], d=d)
        for cab in cabezas:
            a = sel(al, d, cab, "exactitud"); s = sel(al, d, cab, "exactitud_superclase")
            r[f"{cab}_media"], r[f"{cab}_de"] = a.mean(), a.std(ddof=1)
            r[f"{cab}_sup"] = s.mean()
            if cab != "euclidea":
                dif = a - e                                  # diferencia pareada por semilla
                r[f"delta_{cab}_media"], r[f"delta_{cab}_de"] = dif.mean(), dif.std(ddof=1)
                r[f"{cab}_norma"] = sel(al, d, cab, "norma_media").mean()
                r[f"{cab}_frac099"] = sel(al, d, cab, "frac_norma_sobre_0_99").mean()
                r[f"{cab}_nofin"] = int(sel(al, d, cab, "lotes_no_finitos").sum())
        r["parametros"] = sorted({f["parametros"] for f in filas if f["d"] == d})
        resumen.append(r)
json.dump(resumen, open(os.path.join(RES, "resumen.json"), "w"), indent=2, default=float)

print(f"{'alpha':>5} {'drel':>5} {'d':>3} | {'eucl':>13} {'poinc':>13} {'clip':>13} | {'D poinc':>13} {'D clip':>13} | norma  >0.99  nofin")
for r in resumen:
    print(f"{r['alpha']:5.2f} {r['delta_rel']:5.3f} {r['d']:3d} | "
          + " ".join(f"{r[c+'_media']:.3f}±{r[c+'_de']:.3f}" for c in cabezas) + " | "
          + " ".join(f"{r['delta_'+c+'_media']:+.3f}±{r['delta_'+c+'_de']:.3f}" for c in cabezas[1:])
          + f" | {r['poincare_norma']:.3f} {r['poincare_frac099']:.2f} {r['poincare_nofin']}  params={r['parametros']}")

fig, axs = plt.subplots(1, len(dims), figsize=(7.4, 3.5), sharey=True)
for ax, d in zip(np.atleast_1d(axs), dims):
    rr = [r for r in resumen if r["d"] == d]
    x = np.array([r["delta_rel"] for r in rr])
    for cab, col, mk, lab in (("poincare", ORANGE, "o", "Poincaré"), ("poincare_clip", BLUE, "s", "Poincaré con recorte")):
        y = np.array([r[f"delta_{cab}_media"] for r in rr]); e = np.array([r[f"delta_{cab}_de"] for r in rr])
        ax.errorbar(x, y, yerr=e, color=col, marker=mk, ms=6, lw=1.6, capsize=3, label=lab)
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_title(f"$d = {d}$", fontsize=11, color=INK)
    ax.set_xlabel(r"$\delta_{\mathrm{rel}}$ de los datos (menor = más parecido a un árbol)", fontsize=9.5, color=INK)
    ax.grid(color=LINE, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
np.atleast_1d(axs)[0].set_ylabel(r"$\Delta$ exactitud (hiperbólica $-$ euclídea)", fontsize=9.5, color=INK)
np.atleast_1d(axs)[0].legend(frameon=False, fontsize=9, loc="best")
fig.tight_layout()
for ext in ("svg", "pdf", "png"):
    fig.savefig(os.path.join(FIG, f"delta_vs_drel.{ext}"), bbox_inches="tight", pad_inches=0.05, dpi=150)
print("figura lista")
