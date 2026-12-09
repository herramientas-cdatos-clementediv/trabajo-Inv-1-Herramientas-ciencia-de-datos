"""Métricas de clasificación multiclase (C1–C3 de la guía) y pérdida logarítmica.

Convenciones declaradas:
  * F1 macro: promedio simple del F1 por clase. Si una clase no recibe ninguna predicción, su precisión se toma como 0
    (y su F1 como 0); si P + R = 0, F1 = 0. Con clases balanceadas toda clase tiene ejemplos reales.
  * Exactitud de superclase: la clase predicha se lleva a su superclase y se compara con la superclase real.
  * Pérdida logarítmica: entropía cruzada media con probabilidades recortadas a [1e-15, 1].
"""
import numpy as np


def exactitud(y, pred):
    if len(y) == 0:
        raise ValueError("conjunto vacío")
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def matriz_confusion(y, pred, k):
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def f1_macro(y, pred, k):
    m = matriz_confusion(y, pred, k)
    vp = np.diag(m).astype(float)
    pred_pos = m.sum(0).astype(float)
    reales = m.sum(1).astype(float)
    precision = np.divide(vp, pred_pos, out=np.zeros(k), where=pred_pos > 0)
    recall = np.divide(vp, reales, out=np.zeros(k), where=reales > 0)
    den = precision + recall
    f1 = np.divide(2 * precision * recall, den, out=np.zeros(k), where=den > 0)
    return float(f1[reales > 0].mean())


def exactitud_superclase(y, pred, superclase):
    superclase = np.asarray(superclase)
    return exactitud(superclase[np.asarray(y)], superclase[np.asarray(pred)])


def perdida_log(prob, y):
    p = np.clip(prob[np.arange(len(y)), y], 1e-15, 1.0)
    return float(-np.mean(np.log(p)))


def resumen(prob, y, superclase):
    k = prob.shape[1]
    pred = prob.argmax(1)
    return {
        "exactitud": exactitud(y, pred),
        "f1_macro": f1_macro(y, pred, k),
        "exactitud_superclase": exactitud_superclase(y, pred, superclase),
        "perdida_log": perdida_log(prob, y),
    }
