"""Pruebas del prototipo de integración (E4): validación de entradas e idempotencia de la carga."""
import shutil
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from src.comun.base import PARTICIONES, RESULTADOS
from src.integracion.pipeline import ErrorEsquema, ejecutar, leer_predicciones

PRED = RESULTADOS / "comparacion" / "predicciones"


class TestValidacionPredicciones(unittest.TestCase):
    def escribir(self, d, nombre, filas):
        ruta = Path(d) / nombre
        ruta.write_text("id,y,p,yhat\n" + "".join(f"{a},{b},{c},{e}\n" for a, b, c, e in filas), encoding="utf-8")
        return ruta

    def test_rechaza_entradas_invalidas(self):
        clases = {"A": 0, "B": 1}
        with tempfile.TemporaryDirectory() as d:
            ok = self.escribir(d, "e1_propio_s0.csv", [("A", 0, 0.1, 0), ("B", 1, 0.9, 1)])
            self.assertEqual(len(leer_predicciones(ok, clases, {"A", "B"})), 2)
            casos = {
                "e1_propio_s1.csv": [("A", 0, 1.5, 1), ("B", 1, 0.9, 1)],      # probabilidad fuera de rango
                "e1_propio_s2.csv": [("A", 1, 0.1, 0), ("B", 1, 0.9, 1)],      # etiqueta distinta a la del ETL
                "e1_propio_s3.csv": [("A", 0, 0.1, 0)],                        # no cubre toda la prueba
                "e1_propio_s4.csv": [("A", 0, 0.1, 0), ("A", 0, 0.1, 0)],      # ID repetido
                "otro_modelo.csv": [("A", 0, 0.1, 0), ("B", 1, 0.9, 1)],       # nombre no reconocido
            }
            for nombre, filas in casos.items():
                with self.subTest(nombre):
                    with self.assertRaises(ErrorEsquema):
                        leer_predicciones(self.escribir(d, nombre, filas), clases, {"A", "B"})


@unittest.skipUnless((PARTICIONES / "manifiesto.json").exists() and PRED.exists(), "ejecute antes ETL y comparación")
class TestIdempotencia(unittest.TestCase):
    def test_repetir_no_duplica(self):
        with tempfile.TemporaryDirectory() as d:
            entrada = Path(d) / "entrada"
            entrada.mkdir()
            for f in sorted(PRED.glob("e1_propio_s*.csv"))[:2]:
                shutil.copy2(f, entrada / f.name)
            base = Path(d) / "t.db"
            r1 = ejecutar(0.5, entrada, base, Path(d) / "s1")
            r2 = ejecutar(0.5, entrada, base, Path(d) / "s2")
            self.assertEqual((r1["observaciones"], r1["predicciones"]), (r2["observaciones"], r2["predicciones"]))
            self.assertEqual(r1["metricas"], r2["metricas"])
            with closing(sqlite3.connect(base)) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM cargas").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
