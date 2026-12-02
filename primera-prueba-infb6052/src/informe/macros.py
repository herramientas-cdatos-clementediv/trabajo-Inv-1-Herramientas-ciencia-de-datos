"""Genera las cifras y tablas del informe desde los archivos de resultados (ninguna cifra se escribe a mano).

Salida: informes/fuente_informe/generado/cifras.tex y tablas *.tex, que el informe incluye con \\input.
Uso: python -m src.informe.macros
"""
import csv
import json

from src.comun.base import BRUTOS, PARTICIONES, RAIZ, RESULTADOS, leer_json

GEN = RAIZ / "informes" / "fuente_informe" / "generado"


def n(x, d=4):
    """Número con coma decimal para el informe."""
    return f"{x:.{d}f}".replace(".", ",")


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"{m.replace('.', ',')}\\cdot 10^{{{int(e)}}}"


def veredicto(prueba):
    """Lectura textual de una prueba de Wilcoxon pareada con alfa = 0,05."""
    p = prueba.get("wilcoxon_p")
    if p is None:
        return "no se puede contrastar porque todas las diferencias son cero"
    return ("indica una diferencia sistemática entre ambos modelos" if p < 0.05
            else "no permite afirmar una diferencia sistemática entre ambos modelos")


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generar():
    GEN.mkdir(parents=True, exist_ok=True)
    c = {}
    meta = leer_json(BRUTOS / "metadatos_fuente.json")
    cal = leer_json(RESULTADOS / "etl" / "calidad.json")
    man = leer_json(PARTICIONES / "manifiesto.json")
    eda = leer_json(RESULTADOS / "etl" / "eda_resumen.json")
    c.update(FuenteMetodo="descarga desde UCI" if meta["metodo"] == "descarga" else "copia local (" + meta.get("origen", "").replace("_", r"\_") + ")",
             FuenteFecha=meta["fecha_obtencion_utc"][:10], FuenteSha=meta["original"]["sha256"][:16],
             FuenteBytes=f"{meta['original']['bytes']:,}".replace(",", "."),
             Nregistros=cal["registros_validos"], Nincidencias=cal["n_incidencias"],
             NclaseCero=cal["frecuencia_por_clase"]["0"], NclaseUno=cal["frecuencia_por_clase"]["1"],
             NdupFilas=cal["duplicados_exactos"]["filas_involucradas"], NdupGrupos=cal["duplicados_exactos"]["grupos"],
             Ntrain=man["conteos"]["train"]["total"], Nval=man["conteos"]["val"]["total"], Ntest=man["conteos"]["test"]["total"],
             NtrainCero=man["conteos"]["train"]["por_clase"]["0"], NtrainUno=man["conteos"]["train"]["por_clase"]["1"],
             NtestCero=man["conteos"]["test"]["por_clase"]["0"], NvalCero=man["conteos"]["val"]["por_clase"]["0"], NvalUno=man["conteos"]["val"]["por_clase"]["1"], NtestUno=man["conteos"]["test"]["por_clase"]["1"],
             Semilla=man["semilla"],
             **{f"Atipicos{k.capitalize()}": v for k, v in eda["atipicos_iqr_1_5"].items()})

    # E1
    cf1 = leer_json(RESULTADOS / "e1" / "config_final.json")
    m1 = leer_json(RESULTADOS / "e1" / "metricas.json")
    grad = leer_csv(RESULTADOS / "e1" / "verificacion_gradientes.csv")
    xor = leer_json(RESULTADOS / "e1" / "sanidad_xor.json")
    hist = leer_csv(RESULTADOS / "e1" / "historia.csv")
    sel1 = leer_csv(RESULTADOS / "e1" / "seleccion.csv")
    c.update(EunoH=cf1["h"], EunoEta=n(cf1["eta"], 2).rstrip("0").rstrip(","), EunoEpoca=cf1["mejor_epoca"],
             EunoEpocasCorridas=len(hist), EunoLote=cf1["lote"], EunoEpocasMax=cf1["epocas_max"], EunoPaciencia=cf1["paciencia"],
             EunoGradN=len(grad), EunoGradRelMax=sci(max(float(g["error_rel"]) for g in grad)),
             EunoGradAbsMax=sci(max(float(g["error_abs"]) for g in grad)),
             EunoXorIni=n(xor["perdida_inicial"]), EunoXorFin=n(xor["perdida_final"]),
             EunoPerdTrainFin=n(float(hist[cf1["mejor_epoca"] - 1]["perdida_train"]), 5),
             EunoPerdValFin=n(float(hist[cf1["mejor_epoca"] - 1]["perdida_val"]), 5),
             EunoSegEnt=n(m1["tiempos_s"]["entrenamiento"], 1), EunoUsInf=n(m1["tiempos_s"]["inferencia_por_registro_us"], 1),
             EunoConfigsTope=sum(1 for s in sel1 if int(s["epocas_corridas"]) == cf1["epocas_max"]),
             EunoPython=m1["entorno"]["python"],
             EunoParada="por presupuesto de épocas" if len(hist) >= cf1["epocas_max"] else "por paciencia en validación")
    for parte, clave in (("validacion", "Val"), ("prueba", "Test")):
        mm = m1[parte]
        c.update({f"Euno{clave}Acc": n(mm["accuracy"]), f"Euno{clave}Prec": n(mm["precision"]),
                  f"Euno{clave}Rec": n(mm["recall"]), f"Euno{clave}Funo": n(mm["f1"]),
                  f"Euno{clave}TP": mm["TP"], f"Euno{clave}TN": mm["TN"], f"Euno{clave}FP": mm["FP"], f"Euno{clave}FN": mm["FN"]})

    # E3
    cf3 = leer_json(RESULTADOS / "e3" / "config_final.json")
    m3 = leer_json(RESULTADOS / "e3" / "metricas.json")
    c.update(EtresHidden=cf3["hidden_layer_sizes"][0], EtresLr=str(cf3["learning_rate_init"]).replace(".", ","),
             EtresIter=cf3["iteraciones"], EtresSklearn=cf3["sklearn"], EtresMaxIter=cf3["max_iter"],
             EtresTestAcc=n(m3["prueba"]["accuracy"]), EtresTestFuno=n(m3["prueba"]["f1"]),
             EtresTestTP=m3["prueba"]["TP"], EtresTestTN=m3["prueba"]["TN"], EtresTestFP=m3["prueba"]["FP"],
             EtresTestFN=m3["prueba"]["FN"], EtresSegEnt=n(m3["tiempos_s"]["entrenamiento"], 2))

    # comparación
    r = leer_json(RESULTADOS / "comparacion" / "resumen.json")
    M, P = r["modelos"], r["pareado_E1_menos_E3"]
    for mod, k in (("e1_propio", "Uno"), ("e3_sklearn", "Tres"), ("baseline", "Base")):
        c.update({f"Cmp{k}AccMedia": n(M[mod]["accuracy"]["media"]), f"Cmp{k}AccDe": n(M[mod]["accuracy"]["de"]),
                  f"Cmp{k}AccMin": n(M[mod]["accuracy"]["min"]), f"Cmp{k}FunoMedia": n(M[mod]["f1"]["media"]),
                  f"Cmp{k}LogMedia": n(M[mod]["perdida_log"]["media"], 5), f"Cmp{k}LogDe": n(M[mod]["perdida_log"]["de"], 5),
                  f"Cmp{k}SegEnt": n(M[mod]["seg_entrenamiento"]["media"], 2),
                  f"Cmp{k}MsInf": n(1000 * M[mod]["seg_inferencia"]["media"], 2)})
    filas = leer_csv(RESULTADOS / "comparacion" / "metricas_por_semilla.csv")
    e1 = [f for f in filas if f["modelo"] == "e1_propio"]
    c.update(CmpSemillas=len(r["semillas"]), CmpUnoPerfectas=sum(1 for f in e1 if float(f["accuracy"]) == 1.0),
             CmpUnoFNtotal=sum(int(f["FN"]) for f in e1), CmpUnoFPtotal=sum(int(f["FP"]) for f in e1),
             CmpLogP=n(P["perdida_log"]["wilcoxon_p"], 4) if P["perdida_log"].get("wilcoxon_p") is not None else "--",
             CmpTiempoP=n(P["seg_entrenamiento"]["wilcoxon_p"], 4) if P["seg_entrenamiento"].get("wilcoxon_p") is not None else "--",
             CmpAccP=n(P["accuracy"]["wilcoxon_p"], 4) if P["accuracy"].get("wilcoxon_p") is not None else "--",
             CmpLogVeredicto=veredicto(P["perdida_log"]), CmpAccVeredicto=veredicto(P["accuracy"]),
             CmpTiempoVeredicto=veredicto(P["seg_entrenamiento"]),
             CmpRazonTiempo=n(M["e1_propio"]["seg_entrenamiento"]["media"] / M["e3_sklearn"]["seg_entrenamiento"]["media"], 0))

    # E4
    integ = leer_csv(RESULTADOS / "integracion" / "metricas_sql.csv")
    err = leer_csv(RESULTADOS / "integracion" / "errores_sql.csv")
    demo = leer_json(RESULTADOS / "integracion" / "demo" / "evidencia_actualizacion.json")
    p4 = demo["pasos"]["4_umbral_0_3"]["metricas"]["e1_propio"]
    p3 = demo["pasos"]["3_nueva_entrada_baseline"]["metricas"]["e1_propio"]
    c.update(IntPred=sum(int(i["corridas"]) for i in integ) * c["Ntest"], IntObsError=len({e["id"] for e in err}),
             IntObsErrorId=err[0]["id"] if err else "--", IntObsErrorSemillas=err[0]["semillas_con_error"] if err else 0,
             IntObsErrorP=n(float(err[0]["p_media"]), 3) if err else "--",
             DemoPredUno=demo["pasos"]["1_carga_inicial"]["predicciones"], DemoPredTres=demo["pasos"]["3_nueva_entrada_baseline"]["predicciones"],
             DemoCargas=demo["pasos"]["4_umbral_0_3"]["cargas"], DemoFNcinco=p3["fn_total"], DemoFNtres=p4["fn_total"],
             DemoAccCinco=n(p3["accuracy_media"]), DemoAccTres=n(p4["accuracy_media"]),
             DemoTodoOK="sí" if all(demo["comprobaciones"].values()) else "no")

    corr = {r[""]: r for r in leer_csv(RESULTADOS / "etl" / "correlacion_train.csv")}
    pares = [(a, b, float(corr[a][b])) for i, a in enumerate(corr) for b in list(corr)[i + 1:]]
    fuerte = max(pares, key=lambda t: abs(t[2]))
    c.update(CorrFuerteA=fuerte[0], CorrFuerteB=fuerte[1], CorrFuerteR=n(fuerte[2], 2),
             PropClaseCero=n(100 * c["NclaseCero"] / c["Nregistros"], 1), PropClaseUno=n(100 * c["NclaseUno"] / c["Nregistros"], 1))
    nombres = {"e1_propio": "E1 · MLP propio", "e3_sklearn": "E3 · MLPClassifier", "baseline": "Baseline mayoritario"}
    with open(GEN / "tabla_e4_sql.tex", "w", encoding="utf-8") as f:
        for i in integ:
            f.write(f"{nombres.get(i['modelo'], i['modelo'])} & {i['corridas']} & {n(float(i['accuracy_media']))} & "
                    f"{n(float(i['accuracy_min']))} & {n(float(i['precision_media']))} & {n(float(i['recall_media']))} & "
                    f"{i['fp_total']} & {i['fn_total']} \\\\\n")

    with open(GEN / "cifras.tex", "w", encoding="utf-8") as f:
        f.write("% Generado por src/informe/macros.py desde resultados/: no editar a mano\n")
        for k, v in c.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # tablas
    with open(GEN / "tabla_e1_seleccion.tex", "w", encoding="utf-8") as f:
        for s in sel1:
            negr = int(s["h"]) == cf1["h"] and float(s["eta"]) == cf1["eta"]
            celdas = [s["h"], s["eta"].replace(".", ","), n(float(s["perdida_val"]), 5), n(float(s["accuracy_val"])),
                      f"{s['mejor_epoca']}/{s['epocas_corridas']}", n(float(s["segundos"]), 1)]
            f.write(" & ".join(f"\\textbf{{{x}}}" if negr else x for x in celdas) + " \\\\\n")
    sel3 = leer_csv(RESULTADOS / "e3" / "seleccion.csv")
    with open(GEN / "tabla_e3_seleccion.tex", "w", encoding="utf-8") as f:
        for s in sel3:
            hid = json.loads(s["hidden_layer_sizes"])[0]
            negr = hid == cf3["hidden_layer_sizes"][0] and float(s["learning_rate_init"]) == cf3["learning_rate_init"]
            celdas = [str(hid), s["learning_rate_init"].replace(".", ","), n(float(s["perdida_val"]), 5),
                      n(float(s["accuracy_val"])), s["iteraciones"], "sí" if s["convergio"] == "True" else "no",
                      n(float(s["segundos"]), 2)]
            f.write(" & ".join(f"\\textbf{{{x}}}" if negr else x for x in celdas) + " \\\\\n")
    with open(GEN / "tabla_comparacion.tex", "w", encoding="utf-8") as f:
        for mod, nombre in (("e1_propio", "E1 · MLP propio"), ("e3_sklearn", "E3 · MLPClassifier"), ("baseline", "Baseline mayoritario")):
            m = M[mod]
            f.write(f"{nombre} & {n(m['accuracy']['media'])} $\\pm$ {n(m['accuracy']['de'])} & {n(m['precision']['media'])} & "
                    f"{n(m['recall']['media'])} & {n(m['f1']['media'])} & {n(m['perdida_log']['media'], 5)} & "
                    f"{n(m['seg_entrenamiento']['media'], 2)} & {n(1000 * m['seg_inferencia']['media'], 2)} \\\\\n")
    print(f"{len(c)} cifras y 3 tablas en {GEN.relative_to(RAIZ)}")


if __name__ == "__main__":
    generar()
