"""Genera las cifras (macros LaTeX) y tablas del informe desde resultados/ y SQLite: el texto no copia números a mano.
Salida: informes/fuente_editable/generado/. Uso: python -m src.informe.macros"""
import json
import re

import numpy as np
import pandas as pd

from src.comun.base import RAIZ, RESULTADOS, cargar_config, leer_json
from src.geometria.poincare import pruebas_propiedades
from src.integracion import registro_sqlite as R

GEN = RAIZ / "informes" / "fuente_editable" / "generado"
A = RESULTADOS / "analisis"
NOM = {"euclidea": "Euclídea", "euclidea_recorte": "Euclídea + recorte", "poincare": "Poincaré",
       "poincare_recorte": "Poincaré + recorte"}


def num(x, dec=2, signo=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}"
    return s.replace(".", "{,}").replace("-", "$-$") if not signo else s.replace(".", "{,}").replace("-", "$-$").replace("+", "$+$")


def pval(p):
    if p is None or np.isnan(p):
        return "--"
    if p < 0.001:
        return "$<$0{,}001"
    return num(p, 3)


def cientifico(x, dec=1):
    if x == 0:
        return "0"
    mant, exp = f"{x:.{dec}e}".split("e")
    return "$" + mant.replace(".", "{,}") + r"\cdot 10^{" + str(int(exp)) + "}$"


def tabla(cab, filas, nombre, alinear):
    cuerpo = "\n".join(" & ".join(f) + r" \\" for f in filas)
    (GEN / f"{nombre}.tex").write_text(
        f"\\begin{{tabular}}{{{alinear}}}\n\\toprule\n{' & '.join(cab)} \\\\\n\\midrule\n{cuerpo}\n\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")


def macros(m):
    lineas = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (GEN / "cifras.tex").write_text("% Generado por src/informe/macros.py: no editar a mano.\n" + "\n".join(lineas) + "\n",
                                    encoding="utf-8")


def ejecutar():
    GEN.mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
    m = {}
    # --- datos
    conj = R.consultar("SELECT * FROM conjuntos ORDER BY tipo DESC, alpha")
    sint = conj[conj.tipo == "sintetico"]
    cal = leer_json(RESULTADOS / "etl" / "calibracion_ruido.json")
    m["Ruido"] = num(cal["elegido"], 2)
    tabla(["$\\alpha$", "$\\delta_{\\mathrm{rel}}$ prototipos", "$\\delta_{\\mathrm{rel}}$ centroides",
           "$\\delta_{\\mathrm{rel}}$ muestras (300)", "Logística, validación"],
          [[num(r.alpha, 3), num(r.delta_rel_prototipos, 3), num(r.delta_rel_centroides, 3),
            f"{num(r.delta_rel_muestras, 3)} $\\pm$ {num(r.delta_rel_muestras_de, 3)}",
            num(next(d["exactitud_validacion"] for d in cal["detalle"] if np.isclose(d["ruido"], cal["elegido"]) and np.isclose(d["alpha"], r.alpha)), 3)]
           for r in sint.itertuples()], "tabla_conjuntos", "rrrrr")
    m["DrelMax"], m["DrelMin"] = num(sint.delta_rel_centroides.max(), 3), num(sint.delta_rel_centroides.min(), 3)
    cif = conj[conj.tipo == "cifar100"]
    if not cif.empty:
        c = cif.iloc[0]
        m["DrelCifar"] = num(c.delta_rel_centroides, 3)
        m["DrelCifarMuestras"] = f"{num(c.delta_rel_muestras, 3)} $\\pm$ {num(c.delta_rel_muestras_de, 3)}"
        rc = leer_json(RESULTADOS / "etl" / "cifar100_resumen.json")
        m["CifarDupTest"] = str(rc["validacion"]["duplicados_exactos_test_en_train"])
        m["CifarDupTrain"] = str(rc["validacion"]["duplicados_exactos_dentro_de_train"])
        m["CifarSha"] = rc["fuente"]["sha256"][:16]
        e = leer_json(RESULTADOS / "etl" / "eda_cifar100.json")
        m["CifarDentro"], m["CifarEntre"] = num(e["distancia_media_dentro_superclase"], 2), num(e["distancia_media_entre_superclases"], 2)
        m["CifarAUC"] = num(e["auc_dentro_menor_que_entre"], 2)
    # --- OE1
    res, ok = pruebas_propiedades()
    tabla(["Propiedad", "Resultado", "Criterio"],
          [[etiqueta, cientifico(v, 2) if v < 0.01 else num(v, 6), c]
           for etiqueta, v, c in zip(
               [r"$\max\lvert x\oplus 0 - x\rvert$ (neutro por la derecha)", r"$\max\lvert 0\oplus x - x\rvert$ (neutro por la izquierda)",
                r"$\max\lvert (-x)\oplus x\rvert$ (inverso)", r"$\max\lvert \exp_0(\log_0 x) - x\rvert$ (mapas inversos)",
                r"$\max\lVert \exp_0(v)\rVert$ (no sale de la bola)",
                r"$\max\lvert d(0,x) - 2\operatorname{artanh}\lVert x\rVert\rvert$ (distancia al origen)",
                r"$\max\lvert x\oplus y - y\oplus x\rvert$ (no conmutativa)"],
               res.values(), ["$<10^{-12}$", "$<10^{-12}$", "$<10^{-12}$", "$<10^{-10}$", "$<1$", "$<10^{-10}$", "$>10^{-3}$"])],
          "tabla_propiedades", "lrr")
    ver = leer_json(RESULTADOS / "pruebas" / "verificacion.json")
    filas = []
    for f in ver["diferencias_finitas"]:
        nx = "--" if f["norma_x_max"] is None else f"{f['norma_x_max']:.6f}".replace(".", "{,}")
        filas.append([NOM[f["cabeza"]], num(f["norma_v_media"], 1), nx,
                      *[cientifico(f[k]) for k in ("error_h_1e-04", "error_h_1e-06", "error_h_1e-08")]])
    tabla(["Cabeza", r"$\overline{\lVert v\rVert}$", r"$\max\lVert x\rVert$", "$h=10^{-4}$", "$h=10^{-6}$", "$h=10^{-8}$"],
          filas, "tabla_gradientes", "lrrrrr")
    m["PropOk"] = "sí" if ver["propiedades_ok"] else "no"
    # --- búsqueda
    for tipo in ("sintetico", "cifar100"):
        p = RESULTADOS / "busqueda" / f"seleccion_{tipo}.csv"
        if p.exists():
            s = pd.read_csv(p)
            filas = []
            for cab, g in s.groupby("cabeza"):
                filas.append([NOM[cab], f"{(g.tasa == 0.01).mean() * 100:.0f} \\%", f"{g.epocas.median():.0f}",
                              f"{g.epocas.min()}--{g.epocas.max()}", f"{((g.epocas == g.epocas.max()) & (g.epocas == (40 if tipo == 'sintetico' else 30))).sum()}"])
            tabla(["Cabeza", "Tasa $10^{-2}$", "Épocas (mediana)", "Rango", "En el tope"], filas, f"tabla_seleccion_{tipo}", "lrrrr")
            m[f"TopeTasa{'Sint' if tipo == 'sintetico' else 'Cifar'}"] = str(int((s.tasa == 0.01).sum()))
            m[f"NConfig{'Sint' if tipo == 'sintetico' else 'Cifar'}"] = str(len(s))
    # --- resultados
    C = pd.read_csv(A / "contrastes.csv")
    Rz = pd.read_csv(A / "resumen_por_cabeza.csv")
    base = R.consultar("""SELECT c.cabeza, c.prueba_exactitud, c.prueba_perdida_log, c.config, j.tipo, j.alpha
                          FROM corridas c JOIN conjuntos j ON j.conjunto=c.conjunto WHERE c.fase='baseline'""")
    n_eval = R.consultar("SELECT j.tipo, COUNT(*) n FROM corridas c JOIN conjuntos j ON j.conjunto=c.conjunto "
                         "WHERE c.fase='evaluacion' GROUP BY j.tipo")
    n_busq = R.consultar("SELECT COUNT(*) n FROM corridas WHERE fase='busqueda'")
    m["NEvalSint"] = str(int(n_eval.loc[n_eval.tipo == "sintetico", "n"].sum()))
    m["NEvalCifar"] = str(int(n_eval.loc[n_eval.tipo == "cifar100", "n"].sum()))
    m["NBusqueda"] = str(int(n_busq.n[0]))
    S = C[C.tipo == "sintetico"]
    for cab, clave in (("poincare", "P"), ("poincare_recorte", "PR"), ("euclidea_recorte", "ER")):
        g = S[S.cabeza == cab]
        m[f"Sig{clave}Pos"] = str(int((g.significativo & (g.delta_media > 0)).sum()))
        m[f"Sig{clave}Neg"] = str(int((g.significativo & (g.delta_media < 0)).sum()))
        m[f"Delta{clave}Min"], m[f"Delta{clave}Max"] = num(g.delta_media.min(), 3, True), num(g.delta_media.max(), 3, True)
        m[f"Delta{clave}Med"] = num(g.delta_media.mean(), 3, True)
    m["NContrSint"] = str(len(S))
    for cab, clave in (("poincare", "P"), ("poincare_recorte", "PR"), ("euclidea_recorte", "ER")):
        g = S[S.cabeza == cab]
        m[f"DeltaLog{clave}"] = num(g.delta_log_media.mean(), 2, True)
        m[f"DeltaLog{clave}Neg"] = str(int((g.delta_log_media < 0).sum()))
        m[f"DeltaSup{clave}"] = num(g.delta_superclase_media.mean(), 3, True)
    resu = leer_json(A / "resumen.json")
    m["CorrDeltaFUno"] = num(resu["correlacion_delta_exactitud_f1"], 3)
    CV = pd.read_csv(A / "control_vs_recorte_exploratorio.csv")
    tabla(["$d$", "Euclídea + recorte $-$ Poincaré + recorte", r"IC 95 \%"],
          [[str(r.d), num(r.diferencia, 3, True), f"[{num(r.ic_inf, 3, True)}, {num(r.ic_sup, 3, True)}]"] for r in CV.itertuples()],
          "tabla_control_vs_recorte", "rrc")
    # tabla completa de sintéticos (anexo): una fila por alfa y d
    filas = []
    for (alpha, d), g in S.groupby(["alpha", "d"]):
        g = g.set_index("cabeza")
        fila = [num(alpha, 3), num(g.delta_rel.iloc[0], 3), str(d)]
        for cab in ("euclidea_recorte", "poincare", "poincare_recorte"):
            r = g.loc[cab]
            marca = "$^{*}$" if r.significativo else ""
            fila.append(f"{num(r.delta_media, 3, True)}{marca} [{num(r.ic_inf, 3, True)}, {num(r.ic_sup, 3, True)}]")
        filas.append(fila)
    tabla(["$\\alpha$", "$\\delta_{\\mathrm{rel}}$", "$d$", "Euclídea + recorte", "Poincaré", "Poincaré + recorte"],
          filas, "tabla_contrastes_sintetico", "rrrlll")
    # tabla compacta: promedio de Delta por d (sobre alfa) y por grupo de jerarquía
    filas = []
    for d, g in S.groupby("d"):
        fila = [str(d)]
        for cab in ("euclidea_recorte", "poincare", "poincare_recorte"):
            h = g[g.cabeza == cab]
            alta, baja = h[h.alpha >= 0.75], h[h.alpha <= 0.25]
            fila += [num(baja.delta_media.mean(), 3, True), num(alta.delta_media.mean(), 3, True)]
        filas.append(fila)
    tabla(["$d$", "E+r, $\\alpha\\le0{,}25$", "E+r, $\\alpha\\ge0{,}75$", "P, $\\alpha\\le0{,}25$", "P, $\\alpha\\ge0{,}75$",
           "P+r, $\\alpha\\le0{,}25$", "P+r, $\\alpha\\ge0{,}75$"], filas, "tabla_delta_compacta", "rrrrrrr")
    # exactitudes absolutas por d (promedio sobre alfa) y baselines
    Ss = Rz[Rz.tipo == "sintetico"]
    filas = []
    for d, g in Ss.groupby("d"):
        filas.append([str(d)] + [num(g[g.cabeza == c].exactitud.mean(), 3) for c in NOM])
    bl = base[(base.tipo == "sintetico")]
    filas.append(["Logística", num(bl[bl.cabeza == "logistica"].prueba_exactitud.mean(), 3), "", "", ""])
    filas.append(["Mayoritaria", num(bl[bl.cabeza == "mayoritaria"].prueba_exactitud.mean(), 3), "", "", ""])
    tabla(["$d$"] + list(NOM.values()), filas, "tabla_exactitud_sintetico", "lrrrr")
    # hipótesis
    H1 = pd.read_csv(A / "h1_spearman.csv")
    tabla(["Cabeza", "$d$", "$\\rho$ de Spearman", "$p$", "$p$ Holm", "¿A favor?"],
          [[NOM[r.cabeza], str(r.d), num(r.rho, 3, True), pval(r.p), pval(r.p_holm) if not np.isnan(r.p_holm) else "--",
            ("sí" if r.a_favor else "no") if r.cabeza != "euclidea_recorte" else "(control)"]
           for r in H1.sort_values(["cabeza", "d"]).itertuples()], "tabla_h1", "lrrrrl")
    m["HUnoFavor"] = str(int(H1.a_favor.sum()))
    H2 = pd.read_csv(A / "h2_dimension.csv")
    tabla(["Cabeza", "$\\bar\\Delta$, $d=4$", "$\\bar\\Delta$, $d=32$", "Diferencia", "IC 95 \\%", "¿A favor?"],
          [[NOM[r.cabeza], num(r.delta_d4, 3, True), num(r.delta_d32, 3, True), num(r.diferencia, 3, True),
            f"[{num(r.ic_inf, 3, True)}, {num(r.ic_sup, 3, True)}]", "sí" if r.a_favor else "no"] for r in H2.itertuples()],
          "tabla_h2", "lrrrcl")
    T3 = pd.read_csv(A / "h3_estabilidad.csv")
    v3 = leer_json(A / "resumen.json")["h3"]
    t3 = T3[T3.tipo == "sintetico"]
    filas = []
    for (cab, d), g in t3.groupby(["cabeza", "d"]):
        g = g.sort_values("alpha")
        filas.append([NOM[cab], str(d), num(g.frac_borde.iloc[0], 3), num(g.frac_borde.iloc[-1], 3),
                      num(g.norma_media.mean(), 3), str(int(g.colapsos.sum())), str(int(g.no_finitos.sum()))])
    tabla(["Cabeza", "$d$", "Borde, $\\alpha=0$", "Borde, $\\alpha=1$", "Norma media", "Colapsos", "Lotes no finitos"],
          filas, "tabla_h3", "lrrrrrr")
    m["HTresColapsosP"], m["HTresColapsosPR"] = str(v3["colapsos_totales_poincare"]), str(v3["colapsos_totales_poincare_recorte"])
    m["HTresAcero"], m["HTresAuno"] = str(v3["colapsos_mas_no_finitos_alpha0"]), str(v3["colapsos_mas_no_finitos_alpha1"])
    m["HTresFavor"] = "sí" if v3["a_favor"] else "no"
    m["BordeP"] = num(t3[t3.cabeza == "poincare"].frac_borde.mean(), 2)
    m["BordePR"] = num(t3[t3.cabeza == "poincare_recorte"].frac_borde.mean(), 3)
    # CIFAR
    Cc, Rc = C[C.tipo == "cifar100"], Rz[Rz.tipo == "cifar100"]
    if not Cc.empty:
        filas = []
        for d, g in Rc.groupby("d"):
            fila = [str(d)]
            for cab in NOM:
                r = g[g.cabeza == cab].iloc[0]
                txt = f"{num(r.exactitud, 3)} $\\pm$ {num(r.exactitud_de, 3)}"
                if cab != "euclidea":
                    k = Cc[(Cc.d == d) & (Cc.cabeza == cab)].iloc[0]
                    txt += f" ({num(k.delta_media, 3, True)}{'$^{*}$' if k.significativo else ''})"
                fila.append(txt)
            filas.append(fila)
        tabla(["$d$"] + list(NOM.values()), filas, "tabla_cifar", "rllll")
        bc = base[base.tipo == "cifar100"]
        m["CifarLog"] = num(bc[bc.cabeza == "logistica"].prueba_exactitud.item(), 3)
        m["CifarLogC"] = str(json.loads(bc[bc.cabeza == "logistica"].config.item())["C"])
        m["CifarMejor"] = num(Rc.exactitud.max(), 3)
        mejor = Rc.loc[Rc.exactitud.idxmax()]
        m["CifarMejorCab"], m["CifarMejorD"] = NOM[mejor.cabeza], str(int(mejor.d))
        m["CifarSigPos"] = str(int((Cc.significativo & (Cc.delta_media > 0)).sum()))
        m["CifarSigNeg"] = str(int((Cc.significativo & (Cc.delta_media < 0)).sum()))
        m["CifarSupMejor"] = num(Rc.superclase.max(), 3)
    # tiempos
    for tipo, clave in (("sintetico", "Sint"), ("cifar100", "Cifar")):
        g = Rz[Rz.tipo == tipo]
        if g.empty:
            continue
        g = g.assign(spe=g.seg_ent / g.epocas)
        t = g.groupby("cabeza").spe.mean()
        m[f"Epoca{clave}E"], m[f"Epoca{clave}P"] = num(t["euclidea"], 3), num(t["poincare"], 3)
        m[f"Sobrecosto{clave}"] = f"{(t['poincare'] / t['euclidea'] - 1) * 100:.0f}"
    for tipo, clave in (("sintetico", "Sint"), ("cifar100", "Cifar")):
        log = RAIZ / "evidencias" / "logs" / f"protocolo_{tipo}_todo.log"
        if log.exists():
            seg = sum(float(x) for x in re.findall(r"terminada en (\d+) s", log.read_text(encoding="utf-8")))
            m[f"Tiempo{clave}Min"] = f"{seg / 60:.0f}"
    tot = R.consultar("SELECT SUM(seg_entrenamiento) s FROM corridas WHERE fase IN ('busqueda','evaluacion')")
    m["HorasCPU"] = num(tot.s[0] / 3600, 1)
    macros(m)
    print(f"{len(m)} cifras y tablas en {GEN.relative_to(RAIZ)}")


if __name__ == "__main__":
    ejecutar()
