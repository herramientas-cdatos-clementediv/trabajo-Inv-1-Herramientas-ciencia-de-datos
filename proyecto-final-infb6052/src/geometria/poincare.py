"""Operaciones en la bola de Poincaré con curvatura -1, en NumPy y float64.

Convención: los puntos son filas (n, d). Cada función que participa en el entrenamiento tiene su derivada
escrita a mano (sufijo _atras), que se verifica por diferencias finitas en tests/test_gradientes.py.

    B^d = {x en R^d : ||x|| < 1}
    lambda_x = 2 / (1 - ||x||^2)                                   factor conforme
    exp_0(v) = tanh(||v||) v / ||v||                              del espacio tangente en 0 a la bola
    log_0(x) = artanh(||x||) x / ||x||                            inversa de exp_0
    x (+) y = ((1 + 2<x,y> + ||y||^2) x + (1 - ||x||^2) y) / (1 + 2<x,y> + ||x||^2 ||y||^2)   suma de Möbius
"""
import numpy as np

EPS_BORDE = 1e-5            # los puntos se proyectan a ||x|| <= 1 - EPS_BORDE
EPS_NORMA = 1e-15           # evita dividir por cero en ||v|| = 0


def _norma(v):
    return np.sqrt(np.sum(v * v, axis=-1, keepdims=True))


def factor_conforme(x):
    return 2.0 / (1.0 - np.sum(x * x, axis=-1, keepdims=True))


def exp0(v, eps_borde=EPS_BORDE):
    """exp_0 seguido de la proyección a ||x|| <= 1 - eps_borde (en float64, tanh llega a 1 con ||v|| > ~19)."""
    n = np.maximum(_norma(v), EPS_NORMA)
    rho = np.minimum(np.tanh(n), 1.0 - eps_borde)
    return rho * v / n


def exp0_atras(v, gx, eps_borde=EPS_BORDE):
    """Gradiente respecto de v dado el gradiente gx respecto de x = exp0(v).

    x = rho(n) * u, con n = ||v||, u = v / n. dx = rho'(n) (u.dv) u + (rho / n) (dv - (u.dv) u).
    rho' = 1 - tanh^2 mientras no actúe la proyección; con proyección rho es constante y rho' = 0.
    """
    n = np.maximum(_norma(v), EPS_NORMA)
    u = v / n
    t = np.tanh(n)
    proyectado = t > 1.0 - eps_borde
    rho = np.where(proyectado, 1.0 - eps_borde, t)
    drho = np.where(proyectado, 0.0, 1.0 - t * t)
    ug = np.sum(u * gx, axis=-1, keepdims=True)
    return drho * ug * u + (rho / n) * (gx - ug * u)


def log0(x, eps_borde=EPS_BORDE):
    n = np.clip(_norma(x), EPS_NORMA, 1.0 - eps_borde)
    return np.arctanh(n) * x / n


def mobius_suma(x, y):
    xy = np.sum(x * y, axis=-1, keepdims=True)
    x2 = np.sum(x * x, axis=-1, keepdims=True)
    y2 = np.sum(y * y, axis=-1, keepdims=True)
    num = (1 + 2 * xy + y2) * x + (1 - x2) * y
    return num / (1 + 2 * xy + x2 * y2)


def distancia(x, y):
    """d(x, y) = arcosh(1 + 2 ||x - y||^2 / ((1 - ||x||^2)(1 - ||y||^2)))."""
    dif = np.sum((x - y) ** 2, axis=-1)
    den = (1 - np.sum(x * x, axis=-1)) * (1 - np.sum(y * y, axis=-1))
    return np.arccosh(1 + 2 * dif / den)


def recortar(v, radio):
    """Recorte de norma de Guo et al. (2022): v * min(1, radio / ||v||)."""
    n = np.maximum(_norma(v), EPS_NORMA)
    return v * np.minimum(1.0, radio / n)


def recortar_atras(v, g, radio):
    """Gradiente del recorte: identidad si ||v|| <= radio; si no, v' = radio * u y solo pasa la parte tangencial."""
    n = np.maximum(_norma(v), EPS_NORMA)
    u = v / n
    activo = n > radio
    tang = (radio / n) * (g - np.sum(u * g, axis=-1, keepdims=True) * u)
    return np.where(activo, tang, g)


def pruebas_propiedades(semilla=0, n=500, d=8):
    """Propiedades algebraicas que debe cumplir la implementación (tabla 'pruebas' del informe)."""
    rng = np.random.default_rng(semilla)
    x = exp0(rng.normal(size=(n, d)) * 0.4)
    y = exp0(rng.normal(size=(n, d)) * 0.4)
    v = rng.normal(size=(n, d)) * 3
    cero = np.zeros_like(x)
    res = {
        "x ⊕ 0 = x": float(np.abs(mobius_suma(x, cero) - x).max()),
        "0 ⊕ x = x": float(np.abs(mobius_suma(cero, x) - x).max()),
        "(−x) ⊕ x = 0": float(np.abs(mobius_suma(-x, x)).max()),
        "exp0(log0(x)) = x": float(np.abs(exp0(log0(x)) - x).max()),
        "‖exp0(v)‖ < 1": float(_norma(exp0(v)).max()),
        "d(0, x) = 2 artanh‖x‖": float(np.abs(distancia(cero, x) - 2 * np.arctanh(_norma(x)[:, 0])).max()),
        "no conmutativa: máx |x⊕y − y⊕x|": float(np.abs(mobius_suma(x, y) - mobius_suma(y, x)).max()),
    }
    ok = (res["x ⊕ 0 = x"] < 1e-12 and res["0 ⊕ x = x"] < 1e-12 and res["(−x) ⊕ x = 0"] < 1e-12
          and res["exp0(log0(x)) = x"] < 1e-10 and res["‖exp0(v)‖ < 1"] < 1.0
          and res["d(0, x) = 2 artanh‖x‖"] < 1e-10 and res["no conmutativa: máx |x⊕y − y⊕x|"] > 1e-3)
    return res, ok
