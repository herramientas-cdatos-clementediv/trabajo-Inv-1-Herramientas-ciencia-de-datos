"""Pruebas del MLP propio (E1). Ejecutar: python -m unittest discover -s tests -v"""
import math
import unittest

from src.red_desde_cero.mlp import MLP, bce_desde_logit, sigmoide
from src.red_desde_cero.verificacion import caso_guia, comprobar_gradientes, sanidad_xor


class TestFuncionesEscalares(unittest.TestCase):
    def test_sigmoide_estable_y_centrada(self):
        self.assertAlmostEqual(sigmoide(0.0), 0.5, delta=1e-12)
        self.assertTrue(0.0 <= sigmoide(-1000.0) < 1e-300 + 1e-12)
        self.assertEqual(sigmoide(1000.0), 1.0)

    def test_bce_finita_en_extremos(self):
        self.assertTrue(math.isfinite(bce_desde_logit(1000.0, 0)))
        self.assertTrue(math.isfinite(bce_desde_logit(-1000.0, 1)))
        self.assertAlmostEqual(bce_desde_logit(1000.0, 0), 1000.0, places=9)

    def test_bce_coincide_con_formula_en_p(self):
        for z in (-3.0, -0.2, 0.0, 0.7, 4.0):
            p = sigmoide(z)
            for y in (0, 1):
                directa = -(y * math.log(p) + (1 - y) * math.log(1 - p))
                self.assertAlmostEqual(bce_desde_logit(z, y), directa, places=12)

    def test_bce_rechaza_etiqueta_no_binaria(self):
        with self.assertRaises(ValueError):
            bce_desde_logit(0.0, 2)


class TestEjemploGuia(unittest.TestCase):
    """Valores del ejemplo resuelto (módulo 4.4) y de la comprobación del módulo 4.5 de la guía."""

    def test_neurona_resuelta(self):
        c = caso_guia()
        self.assertAlmostEqual(c["z"], -0.2, places=12)
        self.assertAlmostEqual(c["p"], 0.450166, places=6)
        self.assertAlmostEqual(c["L"], 0.798139, places=6)
        self.assertAlmostEqual(c["delta"], -0.549834, places=6)
        self.assertAlmostEqual(c["w_nuevo"][0], 0.227492, places=6)
        self.assertAlmostEqual(c["w_nuevo"][1], -0.345017, places=6)
        self.assertAlmostEqual(c["b_nuevo"], 0.154983, places=6)

    def test_derivada_sigmoide(self):
        c = caso_guia()
        self.assertAlmostEqual(c["derivada_sigmoide_0_2_analitica"], 0.247517, places=6)
        self.assertAlmostEqual(c["derivada_sigmoide_0_2_numerica"], c["derivada_sigmoide_0_2_analitica"], places=9)


class TestRed(unittest.TestCase):
    def test_gradientes_por_diferencias_finitas(self):
        filas = comprobar_gradientes()
        self.assertEqual(len(filas), 4 * 3 + 3 + 3 + 1)
        malos = [f["parametro"] for f in filas if not f["ok"]]
        self.assertEqual(malos, [], f"gradientes que no coinciden: {malos}")

    def test_gradientes_en_otra_forma(self):
        self.assertTrue(all(f["ok"] for f in comprobar_gradientes(d=2, h=5, n=4, semilla=3)))

    def test_dimensiones_forward(self):
        red = MLP(4, 3, semilla=0)
        c = red.forward([0.1, -0.2, 0.3, 0.4])
        self.assertEqual(len(c["z1"]), 3)
        self.assertEqual(len(c["a1"]), 3)
        self.assertTrue(0 < c["p"] < 1)

    def test_pesos_no_identicos_y_reproducibles(self):
        a, b = MLP(4, 3, semilla=5), MLP(4, 3, semilla=5)
        self.assertEqual(a.W1, b.W1)
        self.assertEqual(len({tuple(f) for f in a.W1}), 3)

    def test_actualizacion_simultanea(self):
        red = MLP(2, 2, semilla=1)
        antes = red.parametros()
        g = red.gradientes_lote([[1.0, -1.0]], [1])
        red.step(g, 0.1)
        self.assertAlmostEqual(red.W2[0], antes["W2"][0] - 0.1 * g["W2"][0], places=15)
        self.assertAlmostEqual(red.W1[1][0], antes["W1"][1][0] - 0.1 * g["W1"][1][0], places=15)
        self.assertAlmostEqual(red.b2, antes["b2"] - 0.1 * g["b2"], places=15)

    def test_entradas_invalidas(self):
        red = MLP(2, 2)
        with self.assertRaises(ValueError):
            red.predict_proba([[1.0]])
        with self.assertRaises(ValueError):
            red.predict_proba([[float("nan"), 1.0]])
        with self.assertRaises(ValueError):
            red.step(red.gradientes_lote([[0.0, 0.0]], [0]), 0.0)
        with self.assertRaises(ValueError):
            red.predict([[0.0, 0.0]], umbral=1.0)

    def test_entrenamiento_determinista(self):
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        y = [0, 1, 1, 0]
        r1, r2 = MLP(2, 4, 3), MLP(2, 4, 3)
        r1.fit(X, y, eta=0.5, lote=2, epocas_max=50, semilla_orden=3)
        r2.fit(X, y, eta=0.5, lote=2, epocas_max=50, semilla_orden=3)
        self.assertEqual(r1.parametros(), r2.parametros())

    def test_sanidad_xor(self):
        r = sanidad_xor()
        self.assertTrue(r["aprende"])
        self.assertLess(r["perdida_final"], r["perdida_inicial"])


if __name__ == "__main__":
    unittest.main()
