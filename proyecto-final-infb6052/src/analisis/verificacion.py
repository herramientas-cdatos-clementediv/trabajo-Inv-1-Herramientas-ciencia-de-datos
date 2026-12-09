"""Cifras de la verificación de OE1 para el informe: propiedades de la geometría y error de las diferencias finitas
por cabeza y régimen (las pruebas unitarias solo afirman que el error queda bajo la tolerancia; aquí se registra
el valor). Uso: python -m src.analisis.verificacion"""
import numpy as np

from src.comun.base import RESULTADOS, guardar_json
from src.geometria.poincare import pruebas_propiedades
from src.modelos.red import CABEZAS, Red
from tests.test_gradientes import error_relativo_maximo

REGIMENES = {"pequeña": 0.3, "media": 3.0, "grande": 40.0}   # escala de W2 -> norma de v (ver docstring de los tests)


def preparar(cabeza, escala, semilla=0):
    rng = np.random.default_rng(semilla)
    red = Red(n_entrada=5, oculta=6, d=3, k=4, cabeza=cabeza, rng=rng)
    red.p["W2"] *= escala
    if "r" in red.p:
        red.p["r"] = rng.normal(0, 0.3, 4)
    return red, rng.normal(size=(7, 5)), rng.integers(0, 4, 7)


def ejecutar():
    res, ok = pruebas_propiedades()
    filas = []
    for cab in CABEZAS:
        for nombre, escala in REGIMENES.items():
            red, X, y = preparar(cab, escala)
            v = red.representacion(X)[2]
            x = red.adelante(X)[1]["x"]
            fila = {"cabeza": cab, "regimen": nombre, "n_parametros": red.n_parametros(),
                    "norma_v_media": float(np.linalg.norm(v, axis=1).mean()),
                    "norma_x_max": None if x is None else float(np.linalg.norm(x, axis=1).max())}
            for h in (1e-4, 1e-6, 1e-8):
                fila[f"error_h_{h:.0e}"] = error_relativo_maximo(red, X, y, h=h)
            filas.append(fila)
    guardar_json({"propiedades": res, "propiedades_ok": ok, "diferencias_finitas": filas},
                 RESULTADOS / "pruebas" / "verificacion.json")
    for f in filas:
        print(f"{f['cabeza']:17s} {f['regimen']:26s} " + "  ".join(f"{k[-5:]}={v:.1e}" for k, v in f.items() if k.startswith("error")))


if __name__ == "__main__":
    ejecutar()
