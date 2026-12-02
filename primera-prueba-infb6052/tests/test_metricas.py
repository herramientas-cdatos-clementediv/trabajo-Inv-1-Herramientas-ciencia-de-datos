"""Pruebas de la función de métricas común (E1, E3 y E4)."""
import unittest

from src.comun.metricas import matriz_confusion, metricas, perdida_logaritmica, predecir_con_umbral


class TestMetricas(unittest.TestCase):
    def test_matriz_de_la_guia(self):
        # filas reales 0/1, columnas predichas 0/1: [[7, 2], [1, 5]]
        y = [0] * 9 + [1] * 6
        yhat = [0] * 7 + [1] * 2 + [0] * 1 + [1] * 5
        m = metricas(y, yhat)
        self.assertEqual((m["TN"], m["FP"], m["FN"], m["TP"]), (7, 2, 1, 5))
        self.assertAlmostEqual(m["accuracy"], 0.8)
        self.assertAlmostEqual(m["precision"], 5 / 7)
        self.assertAlmostEqual(m["recall"], 5 / 6)
        self.assertAlmostEqual(m["f1"], 10 / 13)

    def test_denominador_cero_declarado(self):
        m = metricas([0, 0, 1], [0, 0, 0])
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["f1"], 0.0)
        self.assertTrue(any("precision" in a for a in m["advertencias"]))

    def test_rechaza_etiquetas_no_binarias_y_largos(self):
        with self.assertRaises(ValueError):
            matriz_confusion([0, 2], [0, 1])
        with self.assertRaises(ValueError):
            matriz_confusion([0, 1], [0])

    def test_umbral(self):
        self.assertEqual(predecir_con_umbral([0.2, 0.5, 0.9], 0.5), [0, 1, 1])
        with self.assertRaises(ValueError):
            predecir_con_umbral([0.5], 0.0)

    def test_perdida_logaritmica_finita(self):
        self.assertLess(perdida_logaritmica([1, 0], [1.0, 0.0]), 1e-12)
        self.assertGreater(perdida_logaritmica([1], [0.0]), 30)


if __name__ == "__main__":
    unittest.main()
