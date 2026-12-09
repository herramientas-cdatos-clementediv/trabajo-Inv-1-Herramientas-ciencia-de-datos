"""ETL de CIFAR-100 con características HOG (OE4).

Extracción  : descarga la versión Python oficial desde la página de Krizhevsky (receta autorizada; los datos no se
              redistribuyen ni se versionan). Verifica el MD5 publicado y registra SHA-256, tamaño y fecha.
              Los pickles se leen con un desempaquetador restringido a tipos de NumPy: pickle puede ejecutar código y
              aquí solo se aceptan arreglos.
Validación  : formas, tipo uint8, rangos de etiquetas, 500/100 imágenes por clase, 5 clases por superclase y
              ausencia de imágenes duplicadas entre entrenamiento y prueba (por hash de bytes).
Transformación: escala de grises -> HOG (9 orientaciones, celdas de 8 x 8, bloques de 2 x 2: 324 características).
              Partición: de las 50 000 de entrenamiento se separan 100 por clase para validación (estratificada, con
              semilla); la prueba oficial de 10 000 queda reservada. Estandarización con media y DE de entrenamiento.
Carga       : datos/procesados/cifar100/hog.npz (no versionado), manifiesto con IDs y SHA-256, fila en SQLite.

Uso: python -m src.etl.cifar100
"""
import datetime as dt
import hashlib
import io
import pickle
import tarfile
import urllib.request

import numpy as np

from src.comun.base import (BRUTOS, PARTICIONES, PROCESADOS, RESULTADOS, Cronometro, cargar_config, guardar_json,
                            registro, sha256_archivo)
from src.etl.delta import centroides, delta_rel_exacto, delta_rel_muestreado
from src.integracion import registro_sqlite as R

TAR = BRUTOS / "cifar-100-python.tar.gz"
DIR = PROCESADOS / "cifar100"
PERMITIDOS = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
              ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
              ("numpy._core.multiarray", "scalar")}


class DesempaquetadorRestringido(pickle.Unpickler):
    def find_class(self, modulo, nombre):
        if (modulo, nombre) in PERMITIDOS:
            return super().find_class(modulo, nombre)
        raise pickle.UnpicklingError(f"tipo no permitido en el pickle: {modulo}.{nombre}")


def md5_archivo(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def descargar(cfg, log):
    c = cfg["cifar100"]
    BRUTOS.mkdir(parents=True, exist_ok=True)
    if not TAR.exists():
        log.info(f"descargando {c['url']}")
        tmp = TAR.with_suffix(".parcial")
        urllib.request.urlretrieve(c["url"], tmp)
        tmp.replace(TAR)
    md5 = md5_archivo(TAR)
    if md5 != c["md5_oficial"]:
        raise ValueError(f"MD5 {md5} distinto del oficial {c['md5_oficial']}: archivo corrupto o alterado")
    meta = {"fuente": "A. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, U. de Toronto, 2009",
            "url": c["url"], "pagina": "https://www.cs.toronto.edu/~kriz/cifar.html",
            "condicion_de_uso": "la página oficial pide citar el reporte técnico; no declara una licencia explícita. "
                                "No se redistribuyen imágenes ni características.",
            "md5_oficial_verificado": md5, "sha256": sha256_archivo(TAR), "bytes": TAR.stat().st_size,
            "fecha_obtencion_utc": dt.datetime.fromtimestamp(TAR.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds")}
    guardar_json(meta, BRUTOS / "metadatos_cifar100.json")
    log.info(f"archivo verificado: MD5 oficial OK, SHA-256 {meta['sha256'][:16]}…, {meta['bytes'] / 1e6:.1f} MB")
    return meta


def leer(nombre):
    """Lee un miembro del .tar.gz sin extraer a disco (evita rutas peligrosas del tar)."""
    with tarfile.open(TAR, "r:gz") as t:
        miembro = t.getmember(f"cifar-100-python/{nombre}")
        datos = t.extractfile(miembro).read()
    return DesempaquetadorRestringido(io.BytesIO(datos), encoding="latin1").load()


def validar(tr, te, meta):
    problemas = []
    for nom, d, n in (("train", tr, 50000), ("test", te, 10000)):
        X = d["data"]
        if X.shape != (n, 3072) or X.dtype != np.uint8:
            problemas.append(f"{nom}: forma o tipo inesperado {X.shape} {X.dtype}")
        f, g = np.array(d["fine_labels"]), np.array(d["coarse_labels"])
        if f.min() < 0 or f.max() > 99 or g.min() < 0 or g.max() > 19:
            problemas.append(f"{nom}: etiquetas fuera de rango")
        if set(np.bincount(f, minlength=100)) != {n // 100}:
            problemas.append(f"{nom}: clases desbalanceadas")
    f, g = np.array(tr["fine_labels"]), np.array(tr["coarse_labels"])
    mapa = {}
    for a, b in zip(f, g):
        if mapa.setdefault(int(a), int(b)) != b:
            problemas.append(f"la clase {a} aparece en dos superclases")
            break
    sup = np.array([mapa[i] for i in range(100)])
    if set(np.bincount(sup, minlength=20)) != {5}:
        problemas.append("alguna superclase no tiene 5 clases")
    h_tr = {hashlib.sha1(x.tobytes()).digest() for x in tr["data"]}
    dup = sum(hashlib.sha1(x.tobytes()).digest() in h_tr for x in te["data"])
    dup_internos = 50000 - len(h_tr)
    if len(meta["fine_label_names"]) != 100 or len(meta["coarse_label_names"]) != 20:
        problemas.append("meta sin 100 nombres finos o 20 gruesos")
    if problemas:
        raise ValueError("; ".join(problemas))
    return sup, {"duplicados_exactos_test_en_train": int(dup), "duplicados_exactos_dentro_de_train": int(dup_internos)}


def hog_lote(X, hcfg):
    from skimage.color import rgb2gray
    from skimage.feature import hog
    imgs = X.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.array([hog(rgb2gray(im), orientations=hcfg["orientaciones"],
                         pixels_per_cell=tuple(hcfg["pixeles_por_celda"]),
                         cells_per_block=tuple(hcfg["celdas_por_bloque"]), feature_vector=True)
                     for im in imgs], dtype=np.float32)


def ejecutar():
    cfg = cargar_config()
    log = registro("etl_cifar100")
    R.crear_esquema()
    meta_fuente = descargar(cfg, log)
    tr, te, meta = leer("train"), leer("test"), leer("meta")
    sup, dups = validar(tr, te, meta)
    log.info(f"validación OK: 50 000 + 10 000 imágenes, 100 clases, 20 superclases de 5 clases; {dups}")
    with Cronometro() as c:
        H_tr, H_te = hog_lote(tr["data"], cfg["cifar100"]["hog"]), hog_lote(te["data"], cfg["cifar100"]["hog"])
    log.info(f"HOG: {H_tr.shape[1]} características por imagen en {c.segundos:.0f} s")
    if not (np.all(np.isfinite(H_tr)) and np.all(np.isfinite(H_te))):
        raise ValueError("HOG produjo valores no finitos")
    y_all, y_te = np.array(tr["fine_labels"]), np.array(te["fine_labels"])
    rng = np.random.default_rng(cfg["cifar100"]["semilla_particion"])
    n_va = cfg["cifar100"]["validacion_por_clase"]
    va = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y_all == k))[:n_va] for k in range(100)]))
    trn = np.setdiff1d(np.arange(len(y_all)), va)
    media, de = H_tr[trn].mean(0), H_tr[trn].std(0)
    de_seguro = np.where(de > 0, de, 1.0)
    constantes = int((de == 0).sum())
    Z = lambda A: ((A - media) / de_seguro).astype(np.float32)
    ids_all = np.array([f"C100-TR-{i + 1:05d}" for i in range(len(y_all))])
    ids_te = np.array([f"C100-TE-{i + 1:05d}" for i in range(len(y_te))])
    DIR.mkdir(parents=True, exist_ok=True)
    ruta = DIR / "hog.npz"
    np.savez(ruta, Xtr=Z(H_tr[trn]), ytr=y_all[trn], Xva=Z(H_tr[va]), yva=y_all[va], Xte=Z(H_te), yte=y_te,
             superclase=sup, ids_tr=ids_all[trn], ids_va=ids_all[va], ids_te=ids_te, media=media, de=de)
    sha = sha256_archivo(ruta)
    Ztr = Z(H_tr[trn]).astype(np.float64)
    dr_c = delta_rel_exacto(centroides(Ztr, y_all[trn]))
    dr_m, dr_s = delta_rel_muestreado(Ztr, n=300, repeticiones=5, semilla=0)
    guardar_json({"conjunto": "cifar100_hog", "sha256_npz": sha, "regla": f"{n_va} por clase de train a validación, "
                  f"semilla {cfg['cifar100']['semilla_particion']}; prueba oficial reservada",
                  "conteos": {"entrenamiento": len(trn), "validacion": len(va), "prueba": len(y_te)},
                  "ids": {"validacion": ids_all[va].tolist()}}, PARTICIONES / "cifar100_hog.json")
    R.registrar_conjunto(dict(conjunto="cifar100_hog", tipo="cifar100", alpha=None, ruido=None, n_clases=100,
                              n_entrenamiento=len(trn), n_validacion=len(va), n_prueba=len(y_te),
                              n_caracteristicas=H_tr.shape[1], delta_rel_centroides=dr_c, delta_rel_prototipos=None,
                              delta_rel_muestras=dr_m, delta_rel_muestras_de=dr_s, sha256=sha,
                              ruta="datos/procesados/cifar100/hog.npz"))
    resumen = {"fuente": meta_fuente, "validacion": dups, "caracteristicas_constantes_en_train": constantes,
               "hog": cfg["cifar100"]["hog"], "n_caracteristicas": int(H_tr.shape[1]),
               "particion": {"entrenamiento": int(len(trn)), "validacion": int(len(va)), "prueba": int(len(y_te))},
               "delta_rel_centroides": dr_c, "delta_rel_muestras": [dr_m, dr_s],
               "nombres_clases": meta["fine_label_names"], "nombres_superclases": meta["coarse_label_names"],
               "superclase_de_cada_clase": sup.tolist()}
    guardar_json(resumen, RESULTADOS / "etl" / "cifar100_resumen.json")
    log.info(f"particiones {len(trn)}/{len(va)}/{len(y_te)} | características constantes: {constantes} | "
             f"delta_rel centroides={dr_c:.4f}, muestras={dr_m:.4f}±{dr_s:.4f} | sha256={sha[:12]}")


if __name__ == "__main__":
    ejecutar()
