"""Función de métricas común a E1, E3 y E4 (Python estándar).

Clase positiva: 1 (configurable). Convención para denominadores cero: la métrica vale 0.0 y se registra
una advertencia en el resultado, sin ocultar los conteos.
"""


def matriz_confusion(y_real, y_pred, positivo=1):
    if len(y_real) != len(y_pred):
        raise ValueError(f"Largos distintos: {len(y_real)} reales y {len(y_pred)} predichas")
    tp = tn = fp = fn = 0
    for r, p in zip(y_real, y_pred):
        if r not in (0, 1) or p not in (0, 1):
            raise ValueError(f"Etiqueta no binaria: real={r}, predicha={p}")
        if r == positivo and p == positivo:
            tp += 1
        elif r != positivo and p != positivo:
            tn += 1
        elif r != positivo and p == positivo:
            fp += 1
        else:
            fn += 1
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def _division(num, den, nombre, advertencias):
    if den == 0:
        advertencias.append(f"{nombre}: denominador cero, se asigna 0.0")
        return 0.0
    return num / den


def metricas(y_real, y_pred, positivo=1):
    """Accuracy, precisión, recall y F1 de la clase positiva, más la matriz y advertencias."""
    m = matriz_confusion(y_real, y_pred, positivo)
    adv = []
    n = m["TP"] + m["TN"] + m["FP"] + m["FN"]
    acc = _division(m["TP"] + m["TN"], n, "accuracy", adv)
    prec = _division(m["TP"], m["TP"] + m["FP"], "precision", adv)
    rec = _division(m["TP"], m["TP"] + m["FN"], "recall", adv)
    f1 = _division(2 * prec * rec, prec + rec, "f1", adv)
    return {"n": n, **m, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "advertencias": adv}


def predecir_con_umbral(probabilidades, umbral):
    if not 0.0 < umbral < 1.0:
        raise ValueError(f"Umbral fuera de (0, 1): {umbral}")
    return [1 if p >= umbral else 0 for p in probabilidades]


def perdida_logaritmica(y_real, probabilidades, eps=1e-15):
    """BCE media a partir de probabilidades, recortadas a [eps, 1 − eps] para evitar log(0).

    Se usa para comparar modelos con la misma función (E1 y E3). El recorte solo afecta a probabilidades
    a menos de 1e-15 de 0 o 1 y se declara en el informe.
    """
    import math
    if len(y_real) != len(probabilidades):
        raise ValueError("Largos distintos")
    total = 0.0
    for y, p in zip(y_real, probabilidades):
        p = min(max(p, eps), 1 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(y_real)
