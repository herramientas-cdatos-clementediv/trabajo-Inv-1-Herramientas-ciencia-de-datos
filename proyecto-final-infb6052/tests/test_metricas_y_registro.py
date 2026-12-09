"""Métricas (C1–C3), estadística y registro SQLite (prueba de integración con una base temporal)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analisis.estadistica import holm
from src.comun import metricas as M
from src.integracion import registro_sqlite as R


class TestMetricas(unittest.TestCase):
    def test_caso_a_mano(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        p = np.array([0, 1, 1, 1, 2, 0])
        self.assertAlmostEqual(M.exactitud(y, p), 4 / 6)
        # F1 por clase: c0 P=1/2 R=1/2 -> 0,5; c1 P=2/3 R=1 -> 0,8; c2 P=1 R=1/2 -> 2/3
        self.assertAlmostEqual(M.f1_macro(y, p, 3), (0.5 + 0.8 + 2 / 3) / 3)

    def test_clase_sin_predicciones_tiene_f1_cero(self):
        y = np.array([0, 1, 2]); p = np.array([0, 1, 1])
        self.assertAlmostEqual(M.f1_macro(y, p, 3), (1 + 2 / 3 + 0) / 3)

    def test_superclase_y_perdida(self):
        sup = np.array([0, 0, 1])
        self.assertEqual(M.exactitud_superclase([0, 2], [1, 2], sup), 1.0)
        prob = np.array([[0.5, 0.5], [0.0, 1.0]])
        self.assertAlmostEqual(M.perdida_log(prob, np.array([0, 1])), -np.log(0.5) / 2)

    def test_conjunto_vacio_es_error(self):
        with self.assertRaises(ValueError):
            M.exactitud([], [])

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class TestRegistro(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "prueba.db"
        R.crear_esquema(self.db)
        R.registrar_conjunto(dict(conjunto="c1", tipo="sintetico", alpha=0.5, ruido=0.1, n_clases=3,
                                  n_entrenamiento=6, n_validacion=3, n_prueba=3, n_caracteristicas=2,
                                  delta_rel_centroides=0.2, delta_rel_prototipos=0.1, delta_rel_muestras=0.3,
                                  delta_rel_muestras_de=0.01, sha256="x", ruta="r"), self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def fila(self, **cambios):
        f = dict(fase="evaluacion", conjunto="c1", cabeza="poincare", d=4, semilla=0, tasa=0.01, epocas=3,
                 val_exactitud=0.5, prueba_exactitud=0.6, norma_media=0.9, config={"lote": 128})
        f.update(cambios)
        return f

    def test_insertar_consultar_y_reemplazar(self):
        R.registrar_corrida(self.fila(), [{"epoca": 1, "perdida_entrenamiento": 1.0, "val_exactitud": 0.4,
                                           "val_perdida_log": 1.1}], self.db)
        R.registrar_corrida(self.fila(prueba_exactitud=0.7), ruta=self.db)      # misma clave: reemplaza
        df = R.consultar("SELECT prueba_exactitud FROM corridas", ruta=self.db)
        self.assertEqual(df.prueba_exactitud.tolist(), [0.7])
        h = R.consultar("SELECT COUNT(*) AS n FROM historial", ruta=self.db)
        self.assertEqual(int(h.n[0]), 0, "el historial de la corrida reemplazada se borra en cascada")

    def test_reglas_de_validacion(self):
        with self.assertRaises(ValueError):
            R.registrar_corrida(self.fila(prueba_exactitud=1.2), ruta=self.db)
        with self.assertRaises(ValueError):
            R.registrar_corrida(self.fila(norma_media=1.0), ruta=self.db)
        with self.assertRaises(Exception):                                     # conjunto inexistente (clave foránea)
            R.registrar_corrida(self.fila(conjunto="no_existe"), ruta=self.db)


if __name__ == "__main__":
    unittest.main()
