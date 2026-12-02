"""E2 · ETL de Banknote Authentication (UCI 267).

Extrae → valida → asigna IDs → parte estratificadamente → ajusta el escalado solo con train → carga.
El archivo original nunca se modifica: todas las transformaciones trabajan sobre copias en memoria.

Uso:
    python -m src.etl.etl                      # descarga el zip oficial de UCI
    python -m src.etl.etl --origen RUTA        # usa una copia local del .zip o del .txt original
"""
import argparse
import csv
import datetime as dt
import hashlib
import math
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from src.comun.base import (BRUTOS, PARTICIONES, PROCESADOS, RESULTADOS, cargar_config, guardar_json,
                            leer_json, registro)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 16), b""):
            h.update(bloque)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- extracción
def extraer(cfg, origen=None, log=None):
    """Deja el original en datos/brutos/ y devuelve su ruta y metadatos de procedencia."""
    BRUTOS.mkdir(parents=True, exist_ok=True)
    nombre_txt = cfg["datos"]["archivo_original"]
    destino_txt = BRUTOS / nombre_txt
    meta = {"fuente": "Banknote Authentication, V. Lohweg (2012), UCI Machine Learning Repository",
            "doi": cfg["datos"]["doi"], "licencia_declarada": cfg["datos"]["licencia"],
            "ficha": "https://archive.ics.uci.edu/dataset/267",
            "fecha_obtencion_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if origen is None:
        url = cfg["datos"]["url_uci"]
        zip_dest = BRUTOS / Path(url).name.replace("+", "_")
        log and log.info(f"Descargando {url}")
        urllib.request.urlretrieve(url, zip_dest)
        meta.update(metodo="descarga", url=url)
        origen = zip_dest
    else:
        origen = Path(origen)
        if not origen.exists():
            raise FileNotFoundError(origen)
        meta.update(metodo="copia_local", origen=str(origen.name))
        if origen.resolve().parent != BRUTOS.resolve():
            shutil.copy2(origen, BRUTOS / origen.name)
            origen = BRUTOS / origen.name
    if origen.suffix == ".zip":
        meta["zip"] = {"archivo": origen.name, "sha256": sha256(origen), "bytes": origen.stat().st_size}
        with zipfile.ZipFile(origen) as z:
            miembro = next(n for n in z.namelist() if n.endswith(nombre_txt))
            with z.open(miembro) as src, open(destino_txt, "wb") as dst:
                shutil.copyfileobj(src, dst)
    elif origen.name != nombre_txt:
        shutil.copy2(origen, destino_txt)
    meta["original"] = {"archivo": nombre_txt, "sha256": sha256(destino_txt), "bytes": destino_txt.stat().st_size}
    guardar_json(meta, BRUTOS / "metadatos_fuente.json")
    log and log.info(f"Original en {destino_txt.name} (sha256 {meta['original']['sha256'][:12]}…)")
    return destino_txt, meta


# ------------------------------------------------------------------------------------------- validación
def validar(ruta_txt, cfg):
    """Lee el original sin encabezado y valida cada fila. No borra ni imputa: informa todo."""
    columnas = cfg["datos"]["columnas"]
    registros, incidencias = [], []
    with open(ruta_txt, encoding="utf-8", newline="") as f:
        for num, fila in enumerate(csv.reader(f), start=1):
            if len(fila) == 0 or all(c.strip() == "" for c in fila):
                incidencias.append({"linea": num, "tipo": "fila_vacia"})
                continue
            if len(fila) != len(columnas):
                incidencias.append({"linea": num, "tipo": "numero_de_campos", "valor": len(fila)})
                continue
            try:
                valores = [float(c) for c in fila[:-1]]
                clase_txt = fila[-1].strip()
                clase = int(clase_txt)
            except ValueError as e:
                incidencias.append({"linea": num, "tipo": "tipo_invalido", "detalle": str(e)})
                continue
            if not all(math.isfinite(v) for v in valores):
                incidencias.append({"linea": num, "tipo": "no_finito"})
                continue
            if clase not in (0, 1) or clase_txt not in ("0", "1"):
                incidencias.append({"linea": num, "tipo": "clase_invalida", "valor": clase_txt})
                continue
            registros.append({"linea": num, **dict(zip(columnas[:-1], valores)), "clase": clase})

    caracteristicas = cfg["datos"]["caracteristicas"]
    claves = Counter(tuple(r[c] for c in caracteristicas) + (r["clase"],) for r in registros)
    grupos_dup = {k: n for k, n in claves.items() if n > 1}
    filas_duplicadas = [r["linea"] for r in registros
                        if claves[tuple(r[c] for c in caracteristicas) + (r["clase"],)] > 1]
    rangos = {c: {"min": min(r[c] for r in registros), "max": max(r[c] for r in registros)} for c in caracteristicas}
    calidad = {
        "lineas_leidas": len(registros) + len(incidencias),
        "registros_validos": len(registros),
        "incidencias": incidencias,
        "n_incidencias": len(incidencias),
        "ausentes": 0 if not any(i["tipo"] in ("fila_vacia", "numero_de_campos") for i in incidencias) else None,
        "no_finitos": sum(1 for i in incidencias if i["tipo"] == "no_finito"),
        "frecuencia_por_clase": dict(sorted(Counter(r["clase"] for r in registros).items())),
        "duplicados_exactos": {"grupos": len(grupos_dup), "filas_involucradas": len(filas_duplicadas),
                               "lineas": filas_duplicadas,
                               "decision": "se conservan: pueden ser mediciones legítimas; se documentan"},
        "rangos": rangos,
    }
    return registros, calidad


# ----------------------------------------------------------------------------------- transformaciones
def asignar_ids(registros):
    """ID estable derivado de la línea del original: BN-0001 … BN-1372."""
    return [{"id": f"BN-{r['linea']:04d}", **r} for r in registros]


def particionar(registros, proporciones, semilla):
    """Partición estratificada reproducible: por clase, permuta con semilla y asigna con regla de redondeo."""
    rng = random.Random(semilla)
    asignacion = {"train": [], "val": [], "test": []}
    for clase in sorted({r["clase"] for r in registros}):
        ids = sorted(r["id"] for r in registros if r["clase"] == clase)
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = round(n * proporciones["train"]), round(n * proporciones["val"])
        if min(n_tr, n_va, n - n_tr - n_va) == 0:
            raise ValueError(f"Clase {clase} con {n} casos: estratificación inviable")
        asignacion["train"] += ids[:n_tr]
        asignacion["val"] += ids[n_tr:n_tr + n_va]
        asignacion["test"] += ids[n_tr + n_va:]
    todos = set(r["id"] for r in registros)
    conjuntos = [set(v) for v in asignacion.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(conjuntos) for b in conjuntos[i + 1:]), "particiones no disjuntas"
    assert set().union(*conjuntos) == todos, "la unión de particiones no es el conjunto original"
    return {k: sorted(v) for k, v in asignacion.items()}


def ajustar_escalador(registros_train, caracteristicas):
    """Media y desviación poblacional (1/N) calculadas solo con train. Si sigma = 0 se usa escala 1."""
    n = len(registros_train)
    params = {}
    for c in caracteristicas:
        mu = sum(r[c] for r in registros_train) / n
        sigma = math.sqrt(sum((r[c] - mu) ** 2 for r in registros_train) / n)
        params[c] = {"media": mu, "desviacion": sigma, "constante": sigma == 0.0,
                     "escala_usada": sigma if sigma > 0 else 1.0}
    return params


def aplicar_escalador(registro, params):
    return {c: (registro[c] - p["media"]) / p["escala_usada"] for c, p in params.items()}


# ------------------------------------------------------------------------------------------------ carga
def cargar(registros, particiones, params, cfg, meta, calidad):
    """Persiste CSV procesados, manifiesto, escalador y calidad; luego relee y comprueba integridad."""
    PROCESADOS.mkdir(parents=True, exist_ok=True)
    PARTICIONES.mkdir(parents=True, exist_ok=True)
    caracteristicas = cfg["datos"]["caracteristicas"]
    por_id = {r["id"]: r for r in registros}
    part_de = {i: p for p, ids in particiones.items() for i in ids}

    for nombre, ids in particiones.items():
        with open(PROCESADOS / f"{nombre}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", *caracteristicas, "clase"])
            for i in ids:
                esc = aplicar_escalador(por_id[i], params)
                w.writerow([i, *[repr(esc[c]) for c in caracteristicas], por_id[i]["clase"]])
    with open(PROCESADOS / "todos_sin_escalar.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "linea_original", *caracteristicas, "clase", "particion"])
        for r in registros:
            w.writerow([r["id"], r["linea"], *[repr(r[c]) for c in caracteristicas], r["clase"], part_de[r["id"]]])

    manifiesto = {
        "semilla": cfg["semilla"], "proporciones": cfg["particion"], "fuente_sha256": meta["original"]["sha256"],
        "conteos": {p: {"total": len(ids), "por_clase": dict(sorted(Counter(por_id[i]["clase"] for i in ids).items()))}
                    for p, ids in particiones.items()},
        "ids": particiones,
    }
    guardar_json(manifiesto, PARTICIONES / "manifiesto.json")
    guardar_json({"metodo": "z-score con media y desviación poblacional de train", "parametros": params},
                 PROCESADOS / "escalador.json")
    guardar_json(calidad, RESULTADOS / "etl" / "calidad.json")

    # comprobación de la carga efectiva
    for nombre, ids in particiones.items():
        with open(PROCESADOS / f"{nombre}.csv", encoding="utf-8", newline="") as f:
            leidos = [fila["id"] for fila in csv.DictReader(f)]
        if leidos != ids:
            raise RuntimeError(f"Integridad: {nombre}.csv no coincide con el manifiesto")
    return manifiesto


def ejecutar(origen=None):
    cfg = cargar_config()
    log = registro("e2_etl")
    ruta, meta = extraer(cfg, origen, log)
    registros, calidad = validar(ruta, cfg)
    log.info(f"Validación: {calidad['registros_validos']} registros válidos, {calidad['n_incidencias']} incidencias, "
             f"clases {calidad['frecuencia_por_clase']}, duplicados exactos en "
             f"{calidad['duplicados_exactos']['filas_involucradas']} filas ({calidad['duplicados_exactos']['grupos']} grupos)")
    for inc in calidad["incidencias"]:
        log.warning(f"Incidencia excluida explícitamente: {inc}")
    registros = asignar_ids(registros)
    particiones = particionar(registros, cfg["particion"], cfg["semilla"])
    train = [r for r in registros if r["id"] in set(particiones["train"])]
    params = ajustar_escalador(train, cfg["datos"]["caracteristicas"])
    for c, p in params.items():
        if p["constante"]:
            log.warning(f"Variable constante en train: {c}; se usa escala 1")
    manifiesto = cargar(registros, particiones, params, cfg, meta, calidad)
    for p, c in manifiesto["conteos"].items():
        log.info(f"Partición {p}: {c['total']} registros, por clase {c['por_clase']}")
    log.info("Carga comprobada: los CSV releídos coinciden con el manifiesto")
    return manifiesto


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", help="ruta local al .zip o .txt original (si no se da, se descarga de UCI)")
    ejecutar(ap.parse_args().origen)
