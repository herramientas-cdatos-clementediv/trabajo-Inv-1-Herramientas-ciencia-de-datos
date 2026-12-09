"""OE2 · Generador, delta_rel, partición sin fuga y validaciones del ETL (casos normales y de error)."""
import unittest

import numpy as np

from src.comun.base import cargar_config
from src.etl import sintetico as S
from src.etl.delta import centroides, delta_rel_exacto


class TestDelta(unittest.TestCase):
    def test_ultrametrico_tiene_delta_cero(self):
        # cuatro hojas de un árbol binario equilibrado como vectores ortogonales de ancestros: ultramétrico
        e = np.eye(6)
        hojas = np.array([e[0] + e[2], e[0] + e[3], e[1] + e[4], e[1] + e[5]])
        self.assertAlmostEqual(delta_rel_exacto(hojas), 0.0, places=12)

    def test_cuadricula_plana_tiene_delta_positivo(self):
        malla = np.array([[i, j] for i in range(5) for j in range(5)], dtype=float)
        self.assertGreater(delta_rel_exacto(malla), 0.2)

    def test_puntos_iguales_es_error(self):
        with self.assertRaises(ValueError):
            delta_rel_exacto(np.ones((5, 3)))


class TestGenerador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = cargar_config()

    def test_delta_rel_no_creciente_con_alpha(self):
        drs = []
        for a in self.cfg["sintetico"]["alphas"]:
            protos, _ = S.prototipos(a, self.cfg)
            drs.append(delta_rel_exacto(protos.reshape(len(protos), -1)))
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(drs, drs[1:])), drs)
        self.assertLess(drs[-1], 1e-9, "el árbol puro debe ser ultramétrico")
        self.assertGreater(drs[0], 0.3)

    def test_etiquetas_y_superclase_no_dependen_de_alpha(self):
        _, s0 = S.prototipos(0.0, self.cfg)
        _, s1 = S.prototipos(1.0, self.cfg)
        np.testing.assert_array_equal(s0, s1)
        self.assertEqual(sorted(np.bincount(s0)), [9, 9, 9])

    def test_particion_estratificada_y_disjunta(self):
        X, y, _, protos = S.generar(0.5, 0.15, self.cfg)
        tr, va, te = S.particionar(y, self.cfg)
        self.assertEqual(len(set(tr) | set(va) | set(te)), len(y))
        self.assertFalse(set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        self.assertEqual(set(np.bincount(y[tr])), {180})
        self.assertEqual(set(np.bincount(y[va])), {60})
        ids = np.array([f"SIN-{i:05d}" for i in range(len(y))])
        S.validar(X, y, ids, {"entrenamiento": tr, "validacion": va, "prueba": te}, len(protos))

    def test_validacion_detecta_errores(self):
        X, y, _, protos = S.generar(0.5, 0.15, self.cfg)
        tr, va, te = S.particionar(y, self.cfg)
        ids = np.array([f"SIN-{i:05d}" for i in range(len(y))])
        part = {"entrenamiento": tr, "validacion": va, "prueba": te}
        Xmal = X.copy(); Xmal[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "no finitos"):
            S.validar(Xmal, y, ids, part, len(protos))
        with self.assertRaisesRegex(ValueError, "no disjuntas"):
            S.validar(X, y, ids, {"entrenamiento": tr, "validacion": np.r_[va, tr[:1]], "prueba": te}, len(protos))
        ids_dup = ids.copy(); ids_dup[1] = ids_dup[0]
        with self.assertRaisesRegex(ValueError, "duplicados"):
            S.validar(X, y, ids_dup, part, len(protos))

    def test_centroides(self):
        X = np.array([[0.0], [2.0], [10.0], [12.0]])
        np.testing.assert_allclose(centroides(X, np.array([0, 0, 1, 1])), [[1.0], [11.0]])


if __name__ == "__main__":
    unittest.main()
