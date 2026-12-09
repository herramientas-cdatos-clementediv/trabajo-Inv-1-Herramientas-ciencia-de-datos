"""Demostración funcional reducida para la defensa (menos de un minuto, sin tocar la base oficial).

1. Genera el conjunto sintético con alfa = 1 (árbol) si no existe.
2. Entrena las cuatro cabezas con d = 4 y 2 semillas, con la configuración elegida en validación si ya existe
   (resultados/busqueda/seleccion_sintetico.csv) o con tasa 1e-2 y 15 épocas si no.
3. Registra las corridas en datos/registro/demo.db, consulta la base con SQL e imprime Delta pareada.
4. Comprobación de error: intenta registrar una corrida con exactitud 1,3 y muestra que la validación la rechaza.

Uso: python -m src.experimentos.demo [--alpha 1.0] [--d 4]
"""
import argparse

import pandas as pd

from src.comun.base import DATOS, RAIZ, RESULTADOS, cargar_config, registro
from src.etl import sintetico as S
from src.experimentos.entrenamiento import cargar_conjunto, entrenar
from src.integracion import registro_sqlite as R

DEMO_DB = DATOS / "registro" / "demo.db"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=4)
    a = ap.parse_args()
    cfg = cargar_config()
    log = registro("demo")
    ruta = S.ruta_alpha(a.alpha)
    if not ruta.exists():
        log.info("conjunto no encontrado: se ejecuta el ETL sintético sin recalibrar")
        S.ejecutar(calibrar=False)
    conj = f"sintetico_a{a.alpha:.3f}"
    fila_conj = R.consultar("SELECT * FROM conjuntos WHERE conjunto = ?", (conj,)).iloc[0].to_dict()
    fila_conj.pop("registrado", None)
    if DEMO_DB.exists():
        DEMO_DB.unlink()
    R.crear_esquema(DEMO_DB)
    R.registrar_conjunto(fila_conj, DEMO_DB)
    sel_ruta = RESULTADOS / "busqueda" / "seleccion_sintetico.csv"
    sel = pd.read_csv(sel_ruta) if sel_ruta.exists() else None
    datos = cargar_conjunto(ruta)
    for cab in cfg["modelo"]["cabezas"]:
        if sel is not None:
            r = sel[(sel.conjunto == conj) & (sel.d == a.d) & (sel.cabeza == cab)].iloc[0]
            tasa, ep = float(r.tasa), int(r.epocas)
        else:
            tasa, ep = 1e-2, 15
        for s in (0, 1):
            fila, _ = entrenar(datos, cab, a.d, s, tasa, ep, cfg["modelo"]["oculta_sintetico"], cfg["modelo"]["lote"],
                               con_prueba=True)
            fila.update(fase="evaluacion", conjunto=conj, sha256_conjunto=fila_conj["sha256"])
            R.registrar_corrida(fila, ruta=DEMO_DB)
            log.info(f"{cab:17s} semilla {s}: tasa={tasa:g} épocas={ep:2d} exactitud prueba={fila['prueba_exactitud']:.3f}")
    q = R.consultar("""SELECT c.cabeza, c.semilla, c.prueba_exactitud - e.prueba_exactitud AS delta
                       FROM corridas c JOIN corridas e ON e.semilla = c.semilla AND e.cabeza = 'euclidea'
                       WHERE c.cabeza <> 'euclidea' ORDER BY c.cabeza, c.semilla""", ruta=DEMO_DB)
    print("\nConsulta SQL a demo.db · Δ exactitud pareada por semilla vs. euclídea:\n" + q.round(4).to_string(index=False))
    try:
        R.registrar_corrida({"fase": "evaluacion", "conjunto": conj, "cabeza": "euclidea", "d": a.d, "semilla": 9,
                             "prueba_exactitud": 1.3}, ruta=DEMO_DB)
        print("ERROR: la validación no rechazó la corrida inválida")
    except ValueError as e:
        print(f"\nComprobación de error: corrida con exactitud 1,3 rechazada por la validación → {e}")
    print(f"\nBase de la demostración: {DEMO_DB.relative_to(RAIZ)} (la base oficial no se modifica)")


if __name__ == "__main__":
    main()
