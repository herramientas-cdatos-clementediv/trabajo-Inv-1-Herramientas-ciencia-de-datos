"""Pruebas del ETL (E2): validación, partición estratificada, escalado sin fuga y salidas persistidas."""
import csv
import math
import random
import tempfile
import unittest
from pathlib import Path

from src.comun.base import PARTICIONES, PROCESADOS, cargar_config, leer_json
from src.etl.etl import ajustar_escalador, aplicar_escalador, asignar_ids, particionar, validar


def registros_sinteticos(n0=50, n1=30, semilla=0):
    rng = random.Random(semilla)
    regs = []
    for k, (n, c) in enumerate([(n0, 0)] * 1 + [(n1, 1)]):
        for _ in range(n):
            regs.append({"linea": len(regs) + 1, "varianza": rng.gauss(0, 1), "asimetria": rng.gauss(0, 2),
                         "curtosis": rng.gauss(1, 1), "entropia": rng.gauss(-1, 0.5), "clase": c})
    return asignar_ids(regs)


class TestTransformaciones(unittest.TestCase):
    def setUp(self):
        self.cfg = cargar_config()
        self.regs = registros_sinteticos()

    def test_particion_disjunta_completa_y_estratificada(self):
        p = particionar(self.regs, self.cfg["particion"], 123)
        conj = [set(v) for v in p.values()]
        self.assertTrue(all(a.isdisjoint(b) for i, a in enumerate(conj) for b in conj[i + 1:]))
        self.assertEqual(set().union(*conj), {r["id"] for r in self.regs})
        clase = {r["id"]: r["clase"] for r in self.regs}
        self.assertEqual(sum(clase[i] for i in p["train"]), round(30 * 0.6))
        self.assertEqual(sum(1 - clase[i] for i in p["train"]), round(50 * 0.6))

    def test_particion_reproducible(self):
        self.assertEqual(particionar(self.regs, self.cfg["particion"], 7), particionar(self.regs, self.cfg["particion"], 7))
        self.assertNotEqual(particionar(self.regs, self.cfg["particion"], 7), particionar(self.regs, self.cfg["particion"], 8))

    def test_escalado_solo_con_train(self):
        carac = self.cfg["datos"]["caracteristicas"]
        p = particionar(self.regs, self.cfg["particion"], 1)
        train = [r for r in self.regs if r["id"] in set(p["train"])]
        params = ajustar_escalador(train, carac)
        esc = [aplicar_escalador(r, params) for r in train]
        for c in carac:
            vals = [e[c] for e in esc]
            media = sum(vals) / len(vals)
            de = math.sqrt(sum((v - media) ** 2 for v in vals) / len(vals))
            self.assertAlmostEqual(media, 0.0, places=10)
            self.assertAlmostEqual(de, 1.0, places=10)

    def test_variable_constante(self):
        regs = [{"id": f"x{i}", "a": 3.0} for i in range(5)]
        params = ajustar_escalador(regs, ["a"])
        self.assertTrue(params["a"]["constante"])
        self.assertEqual(aplicar_escalador({"a": 3.0}, params)["a"], 0.0)

    def test_validacion_informa_incidencias(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "datos.txt"
            ruta.write_text("1,2,3,4,0\n1,2,3,0\n1,2,x,4,1\n1,2,3,4,7\n1,2,3,inf,1\n1,2,3,4,0\n", encoding="utf-8")
            regs, cal = validar(ruta, self.cfg)
            self.assertEqual(len(regs), 2)
            tipos = sorted(i["tipo"] for i in cal["incidencias"])
            self.assertEqual(tipos, ["clase_invalida", "no_finito", "numero_de_campos", "tipo_invalido"])
            self.assertEqual(cal["duplicados_exactos"]["filas_involucradas"], 2)


@unittest.skipUnless((PARTICIONES / "manifiesto.json").exists(), "ejecute antes el ETL")
class TestSalidasETL(unittest.TestCase):
    def test_manifiesto_y_csv_coinciden(self):
        man = leer_json(PARTICIONES / "manifiesto.json")
        conj = {k: set(v) for k, v in man["ids"].items()}
        self.assertTrue(conj["train"].isdisjoint(conj["val"]) and conj["train"].isdisjoint(conj["test"])
                        and conj["val"].isdisjoint(conj["test"]))
        for nombre, ids in man["ids"].items():
            with open(PROCESADOS / f"{nombre}.csv", encoding="utf-8") as f:
                self.assertEqual([r["id"] for r in csv.DictReader(f)], ids)

    def test_escalador_corresponde_a_train(self):
        cfg = cargar_config()
        esc = leer_json(PROCESADOS / "escalador.json")["parametros"]
        with open(PROCESADOS / "todos_sin_escalar.csv", encoding="utf-8") as f:
            train = [r for r in csv.DictReader(f) if r["particion"] == "train"]
        for c in cfg["datos"]["caracteristicas"]:
            media = sum(float(r[c]) for r in train) / len(train)
            self.assertAlmostEqual(esc[c]["media"], media, places=10)


if __name__ == "__main__":
    unittest.main()
