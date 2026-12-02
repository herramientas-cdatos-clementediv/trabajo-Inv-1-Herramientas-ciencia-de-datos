"""E3 · MLPClassifier de scikit-learn con el mismo manifiesto, escalado, umbral y función de métricas que E1.

Selecciona arquitectura y tasa inicial con la pérdida logarítmica de validación (mismo criterio que E1) y
evalúa una sola vez la prueba con la configuración fijada.

Uso: python -m src.comparacion.sklearn_mlp
"""
import csv
import warnings

import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from src.comun.base import RESULTADOS, Cronometro, cargar_config, guardar_json, leer_particion, registro
from src.comun.metricas import metricas, perdida_logaritmica, predecir_con_umbral

SALIDA = RESULTADOS / "e3"


def construir(cfg, hidden, lr, semilla):
    e3 = cfg["e3"]
    return MLPClassifier(hidden_layer_sizes=tuple(hidden), activation=e3["activation"], solver=e3["solver"],
                         batch_size=e3["batch_size"], learning_rate_init=lr, max_iter=e3["max_iter"],
                         random_state=semilla, shuffle=True, early_stopping=False)


def ajustar(modelo, X, y):
    """Entrena y devuelve (segundos, advertencias de convergencia)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        with Cronometro() as t:
            modelo.fit(X, y)
    return t.segundos, [str(x.message) for x in w if issubclass(x.category, ConvergenceWarning)]


def proba_positiva(modelo, X, positivo=1):
    col = list(modelo.classes_).index(positivo)
    return [float(f[col]) for f in modelo.predict_proba(X)]


def ejecutar():
    cfg = cargar_config()
    log = registro("e3_sklearn")
    log.info(f"scikit-learn {sklearn.__version__}")
    _, X, y = leer_particion("train")
    ids_va, Xv, yv = leer_particion("val")
    umbral, sem = cfg["umbral"], cfg["e3"]["random_state_seleccion"]
    tabla, mejor = [], None
    for hidden in cfg["e3"]["busqueda"]["hidden_layer_sizes"]:
        for lr in cfg["e3"]["busqueda"]["learning_rate_init"]:
            m = construir(cfg, hidden, lr, sem)
            seg, adv = ajustar(m, X, y)
            pv = proba_positiva(m, Xv)
            ll = perdida_logaritmica(yv, pv)
            mv = metricas(yv, predecir_con_umbral(pv, umbral))
            tabla.append({"hidden_layer_sizes": str(hidden), "learning_rate_init": lr, "perdida_val": ll,
                          "accuracy_val": mv["accuracy"], "f1_val": mv["f1"], "iteraciones": m.n_iter_,
                          "convergio": not adv, "segundos": round(seg, 3)})
            log.info(f"hidden={hidden} lr={lr}: pérdida val {ll:.5f}, acc val {mv['accuracy']:.4f}, "
                     f"{m.n_iter_} iteraciones{' (sin converger)' if adv else ''}, {seg:.2f}s")
            clave = (ll, hidden[0])
            if mejor is None or clave < mejor[0]:
                mejor = (clave, hidden, lr, m, seg, adv)
    SALIDA.mkdir(parents=True, exist_ok=True)
    with open(SALIDA / "seleccion.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tabla[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(tabla)
    _, hidden, lr, m, seg, adv = mejor
    config_final = {"hidden_layer_sizes": hidden, "learning_rate_init": lr, "activation": cfg["e3"]["activation"],
                    "solver": cfg["e3"]["solver"], "batch_size": cfg["e3"]["batch_size"],
                    "max_iter": cfg["e3"]["max_iter"], "random_state": sem, "iteraciones": m.n_iter_,
                    "advertencias_convergencia": adv, "umbral": umbral, "sklearn": sklearn.__version__,
                    "criterio_seleccion": "mínima pérdida logarítmica de validación; desempate por menor capa"}
    guardar_json(config_final, SALIDA / "config_final.json")
    guardar_json({"loss_curve": list(m.loss_curve_)}, SALIDA / "curva_perdida.json")
    log.info(f"Configuración fijada con validación: hidden={hidden}, lr={lr}")

    ids_te, Xt, yt = leer_particion("test")
    with Cronometro() as t_inf:
        pt = proba_positiva(m, Xt)
    pv = proba_positiva(m, Xv)
    res = {"validacion": metricas(yv, predecir_con_umbral(pv, umbral)),
           "prueba": metricas(yt, predecir_con_umbral(pt, umbral)),
           "perdida_log": {"validacion": perdida_logaritmica(yv, pv), "prueba": perdida_logaritmica(yt, pt)},
           "tiempos_s": {"entrenamiento": seg, "inferencia_prueba": t_inf.segundos}}
    guardar_json(res, SALIDA / "metricas.json")
    for nombre, ids, yy, pp in (("val", ids_va, yv, pv), ("test", ids_te, yt, pt)):
        with open(SALIDA / f"predicciones_{nombre}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "y", "p", "yhat"])
            w.writerows([i, a, b, int(b >= umbral)] for i, a, b in zip(ids, yy, pp))
    mt = res["prueba"]
    log.info(f"Prueba (consultada una vez): acc {mt['accuracy']:.4f}, F1 {mt['f1']:.4f}, "
             f"TP={mt['TP']} TN={mt['TN']} FP={mt['FP']} FN={mt['FN']}")


if __name__ == "__main__":
    ejecutar()
