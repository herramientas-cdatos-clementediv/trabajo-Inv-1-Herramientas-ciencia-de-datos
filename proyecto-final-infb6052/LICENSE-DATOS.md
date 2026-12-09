# Licencia, procedencia y atribución de los datos

## Datos sintéticos con jerarquía controlada

Generados por `src/etl/sintetico.py` a partir de `configuracion/config.json` (semilla de datos 2026, semilla de
partición 20261209). Son código propio y se regeneran de forma exacta: no se versionan los `.npz`, solo los
manifiestos de partición (`datos/particiones/sintetico_a*.json`) con IDs y SHA-256 para comprobar que la
regeneración da los mismos datos.

## CIFAR-100

- **Autor y fuente:** A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, reporte técnico,
  Universidad de Toronto, 2009. Página oficial: <https://www.cs.toronto.edu/~kriz/cifar.html>
  (hoy redirige a <https://cave.cs.toronto.edu/kriz/cifar.html>).
- **Condición de uso:** la página oficial pide citar el reporte técnico ("Please cite it if you intend to use this
  dataset") y no declara una licencia explícita. Se usa solo con fines académicos y se cita en el informe.
- **No se redistribuye:** el archivo `cifar-100-python.tar.gz` y las características derivadas (`hog.npz`) están en
  `.gitignore`. `src/etl/cifar100.py` lo descarga de la URL oficial y verifica el MD5 publicado en la página
  (`eb9058c3a382ffc7106e4002c42a8d85`). El SHA-256, el tamaño y la fecha de descarga quedan en
  `datos/brutos/metadatos_cifar100.json`.
- **Derivados versionados:** solo el manifiesto de partición (`datos/particiones/cifar100_hog.json`, índices y
  SHA-256) y los resúmenes en `resultados/etl/`.
- **Advertencias:** CIFAR-100 es un subconjunto de *80 Million Tiny Images*, que sus autores retiraron en 2020 por
  contener términos y contenidos ofensivos (<https://groups.csail.mit.edu/vision/TinyImages/>). Incluye una
  superclase de personas (bebé, niño, niña, hombre, mujer); este trabajo no hace inferencias sobre personas ni
  informa resultados por esas clases.

## Código

El código del repositorio es de Clemente Uribe Ortiz. Usa bibliotecas libres (NumPy, SciPy, pandas, Matplotlib,
scikit-image, scikit-learn) bajo sus propias licencias, y SQLite, de dominio público
(<https://www.sqlite.org/copyright.html>).
