"""OE1 · Verificación por diferencias finitas centradas de TODOS los parámetros de la red con cada cabeza.

Se prueban tres regímenes de la representación v: interior (||v|| pequeña), con recorte activo (||v|| > 1) y con
la proyección al borde activa (||v|| > ~6, solo en la cabeza de Poincaré sin recorte).
Error relativo = |g_analitico - g_numerico| / max(1e-8, |g_analitico| + |g_numerico|).

Junto al borde de la bola (Poincaré sin recorte con ||x|| -> 1), lambda_x llega a ~1e5 y la resta 1 - ||x||^2 pierde
cifras: la diferencia finita queda dominada por el redondeo, no por el truncamiento. Ahí se usa h = 1e-4 y tolerancia
1e-5, y se comprueba además la firma del redondeo: el error AUMENTA al achicar h (con un error de derivada no bajaría).
"""
import unittest

import numpy as np

from src.geometria import poincare as P
from src.modelos.red import CABEZAS, Red, entropia_cruzada

TOL = 1e-6
TOL_BORDE, H_BORDE = 1e-5, 1e-4


def error_relativo_maximo(red, X, y, h=1e-6):
    _, g, _ = red.perdida_y_gradientes(X, y)
    peor = 0.0
    for clave, valor in red.p.items():
        it = np.nditer(valor, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            orig = valor[i]
            valor[i] = orig + h
            lp, _ = entropia_cruzada(red.adelante(X)[0], y)
            valor[i] = orig - h
            lm, _ = entropia_cruzada(red.adelante(X)[0], y)
            valor[i] = orig
            num = (lp - lm) / (2 * h)
            ana = g[clave][i]
            peor = max(peor, abs(ana - num) / max(1e-8, abs(ana) + abs(num)))
    return peor


class TestGradientes(unittest.TestCase):
    def preparar(self, cabeza, escala_v, semilla=0):
        rng = np.random.default_rng(semilla)
        red = Red(n_entrada=5, oculta=6, d=3, k=4, cabeza=cabeza, rng=rng)
        red.p["W2"] *= escala_v                 # controla la norma de v para recorrer los regímenes
        red.p["r"] = rng.normal(0, 0.3, 4) if "r" in red.p else None
        if red.p["r"] is None:
            del red.p["r"]
        X = rng.normal(size=(7, 5))
        y = rng.integers(0, 4, 7)
        return red, X, y

    def test_todas_las_cabezas_y_regimenes(self):
        for cabeza in CABEZAS:
            for escala in (0.3, 3.0):
                with self.subTest(cabeza=cabeza, escala=escala):
                    red, X, y = self.preparar(cabeza, escala)
                    if cabeza == "poincare" and escala > 1:          # puntos con ||x|| > 0,99: régimen de borde
                        self.assertLess(error_relativo_maximo(red, X, y, h=H_BORDE), TOL_BORDE)
                    else:
                        self.assertLess(error_relativo_maximo(red, X, y), TOL)

    def test_proyeccion_al_borde(self):
        red, X, y = self.preparar("poincare", 40.0)
        _, c = red.adelante(X)
        normas_v = np.linalg.norm(c["v"], axis=1)
        self.assertTrue(np.any(np.tanh(normas_v) > 1 - P.EPS_BORDE), "el caso debe activar la proyección")
        self.assertTrue(np.all(np.linalg.norm(c["x"], axis=1) <= 1 - P.EPS_BORDE + 1e-12))
        self.assertLess(error_relativo_maximo(red, X, y, h=H_BORDE), TOL_BORDE)

    def test_error_en_el_borde_es_de_redondeo(self):
        red, X, y = self.preparar("poincare", 3.0)
        errores = [error_relativo_maximo(red, X, y, h=h) for h in (1e-4, 1e-6, 1e-8)]
        self.assertTrue(errores[0] < errores[1] < errores[2], errores)

    def test_igual_numero_de_parametros(self):
        rng = np.random.default_rng(1)
        for d, k in ((4, 27), (32, 100)):
            n = {c: Red(256, 64, d, k, c, rng).n_parametros(solo_cabeza=True) for c in CABEZAS}
            self.assertEqual(set(n.values()), {d * k + k}, n)
            tot = {c: Red(256, 64, d, k, c, rng).n_parametros() for c in CABEZAS}
            self.assertEqual(len(set(tot.values())), 1, tot)


if __name__ == "__main__":
    unittest.main()
