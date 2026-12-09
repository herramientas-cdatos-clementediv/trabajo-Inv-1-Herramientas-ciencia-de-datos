"""OE1 · Propiedades de las operaciones de la bola de Poincaré y casos de error."""
import unittest

import numpy as np

from src.geometria import poincare as P


class TestPropiedades(unittest.TestCase):
    def test_propiedades_algebraicas(self):
        res, ok = P.pruebas_propiedades()
        self.assertTrue(ok, res)

    def test_exp0_nunca_sale_de_la_bola(self):
        v = np.array([[0.0, 0.0], [1e-20, 0.0], [50.0, -50.0], [1e6, 1.0]])
        x = P.exp0(v)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.all(np.linalg.norm(x, axis=1) <= 1 - P.EPS_BORDE + 1e-12))

    def test_log0_finito_en_el_borde(self):
        x = np.array([[1.0, 0.0], [0.6, 0.8]])          # norma exactamente 1: se recorta antes de artanh
        self.assertTrue(np.all(np.isfinite(P.log0(x))))

    def test_recorte(self):
        v = np.array([[0.3, 0.4], [3.0, 4.0]])
        r = P.recortar(v, 1.0)
        np.testing.assert_allclose(r[0], v[0])
        self.assertAlmostEqual(float(np.linalg.norm(r[1])), 1.0)

    def test_factor_conforme_crece_hacia_el_borde(self):
        normas = np.array([0.0, 0.5, 0.9, 0.99])
        lam = P.factor_conforme(normas[:, None])[:, 0]
        np.testing.assert_allclose(lam, 2 / (1 - normas ** 2))
        self.assertTrue(np.all(np.diff(lam) > 0))


if __name__ == "__main__":
    unittest.main()
