"""E1 · Comprobación de gradientes por diferencias finitas centrales y prueba sintética de sanidad (XOR).

Tolerancias: con ε = 1e-5 en doble precisión, el error de truncamiento de la diferencia central es O(ε²) ≈ 1e-10
y el de redondeo ≈ 1e-16/ε ≈ 1e-11. Se exige error relativo ≤ 1e-6, o error absoluto ≤ 1e-8 cuando ambos
gradientes son casi cero (el relativo no es informativo cerca de cero).
"""
import math
import random

from src.red_desde_cero.mlp import MLP, sigmoide

EPS = 1e-5
TOL_REL = 1e-6
TOL_ABS = 1e-8


def _referencias(red):
    """Lista de (nombre, getter, setter) para cada parámetro escalar de la red."""
    refs = []
    for j in range(red.h):
        for k in range(red.d):
            refs.append((f"W1[{j}][{k}]", lambda j=j, k=k: red.W1[j][k],
                         lambda v, j=j, k=k: red.W1[j].__setitem__(k, v)))
        refs.append((f"b1[{j}]", lambda j=j: red.b1[j], lambda v, j=j: red.b1.__setitem__(j, v)))
        refs.append((f"W2[{j}]", lambda j=j: red.W2[j], lambda v, j=j: red.W2.__setitem__(j, v)))
    refs.append(("b2", lambda: red.b2, lambda v: setattr(red, "b2", v)))
    return refs


def comprobar_gradientes(d=4, h=3, n=6, semilla=7):
    """Compara el gradiente analítico del lote con la diferencia central para todos los parámetros."""
    rng = random.Random(semilla)
    red = MLP(d, h, semilla=semilla)
    red.b1 = [rng.uniform(-0.5, 0.5) for _ in range(h)]
    red.b2 = rng.uniform(-0.5, 0.5)
    X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    y = [rng.randint(0, 1) for _ in range(n)]
    g = red.gradientes_lote(X, y)
    analitico = {}
    for j in range(h):
        for k in range(d):
            analitico[f"W1[{j}][{k}]"] = g["W1"][j][k]
        analitico[f"b1[{j}]"] = g["b1"][j]
        analitico[f"W2[{j}]"] = g["W2"][j]
    analitico["b2"] = g["b2"]
    filas = []
    for nombre, get, put in _referencias(red):
        v = get()
        put(v + EPS); lp = red.perdida(X, y)
        put(v - EPS); lm = red.perdida(X, y)
        put(v)
        num = (lp - lm) / (2 * EPS)
        ana = analitico[nombre]
        abs_err = abs(ana - num)
        rel_err = abs_err / max(abs(ana), abs(num), 1e-300)
        ok = rel_err <= TOL_REL or abs_err <= TOL_ABS
        filas.append({"parametro": nombre, "analitico": ana, "numerico": num, "error_abs": abs_err,
                      "error_rel": rel_err, "ok": ok})
    return filas


def caso_guia():
    """Reproduce el ejemplo resuelto de la guía (una neurona) y la derivada de la sigmoide en 0,2."""
    x, w, b, y, eta = (0.5, 1.0), [0.2, -0.4], 0.1, 1, 0.1
    z = sum(wi * xi for wi, xi in zip(w, x)) + b
    p = sigmoide(z)
    L = -math.log(p)
    delta = p - y
    gw = [delta * xi for xi in x]
    w_nuevo = [wi - eta * gi for wi, gi in zip(w, gw)]
    b_nuevo = b - eta * delta
    deriv_num = (sigmoide(0.2 + EPS) - sigmoide(0.2 - EPS)) / (2 * EPS)
    deriv_ana = sigmoide(0.2) * (1 - sigmoide(0.2))
    return {"z": z, "p": p, "L": L, "delta": delta, "dL_dw": gw, "w_nuevo": w_nuevo, "b_nuevo": b_nuevo,
            "derivada_sigmoide_0_2_numerica": deriv_num, "derivada_sigmoide_0_2_analitica": deriv_ana}


def sanidad_xor(h=4, eta=0.5, epocas=3000, semilla=1):
    """XOR con capa oculta no lineal: comprueba que la red puede ajustar una frontera no lineal.

    No comprueba generalización (se evalúa sobre los mismos 4 puntos) ni que toda configuración converja.
    """
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0, 1, 1, 0]
    red = MLP(2, h, semilla=semilla)
    perdida_inicial = red.perdida(X, y)
    res = red.fit(X, y, eta=eta, lote=4, epocas_max=epocas, semilla_orden=semilla)
    return {"h": h, "eta": eta, "epocas": epocas, "semilla": semilla, "perdida_inicial": perdida_inicial,
            "perdida_final": res["historia"][-1]["perdida_train"], "probabilidades": red.predict_proba(X),
            "predicciones": red.predict(X), "reales": y, "aprende": red.predict(X) == y}
