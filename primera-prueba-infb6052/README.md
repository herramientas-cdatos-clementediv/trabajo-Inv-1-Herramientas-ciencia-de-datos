# Primera Prueba · INFB6052 Herramientas para Ciencia de Datos

Red neuronal desde cero, ingeniería de datos, comparación con una biblioteca, integración analítica y anteproyecto.
Universidad Tecnológica Metropolitana · Prof. Dr. Ing. Michael Miranda Sandoval · Clemente Uribe Ortiz.

| Documento | Enlace |
|---|---|
| Informe de los ejercicios E1–E4 (PDF) | [informes/informe_ejercicios.pdf](informes/informe_ejercicios.pdf) |
| Anteproyecto (PDF) | [informes/anteproyecto.pdf](informes/anteproyecto.pdf) |
| Fuentes LaTeX de ambos informes | [informes/fuente_informe/](informes/fuente_informe/) |
| Presentación del anteproyecto | [presentaciones/](presentaciones/) |
| Fuentes de datos y herramientas | [referencias/fuentes_datasets_y_herramientas.md](referencias/fuentes_datasets_y_herramientas.md) |
| Licencia y atribución de datos | [LICENSE-DATOS.md](LICENSE-DATOS.md) |

## Arquitectura

```
UCI 267 (zip oficial) ─► src/etl/etl.py ─► datos/procesados/*.csv + datos/particiones/manifiesto.json
                                              │
              ┌───────────────────────────────┼───────────────────────────────┐
              ▼                               ▼                               ▼
   src/red_desde_cero (E1)        src/comparacion/sklearn_mlp (E3)     src/etl/eda.py (E2)
   MLP en Python estándar          MLPClassifier                        figuras de EDA
              └──────────────► src/comparacion/comparar.py ◄──────────────┘
                               10 semillas pareadas + baseline
                                              │ predicciones CSV
                                              ▼
                               src/integracion/pipeline.py (E4)
                               validación → SQLite → SQL → reporte
```

Diagrama completo, con la alternativa comercial por roles: [figuras_resultados/e4_arquitecturas.png](figuras_resultados/e4_arquitecturas.png).

## Entorno (stack de la primera guía)

Python 3.10 o superior, VS Code con extensiones Python y Jupyter, Git, `.venv`, NumPy, Pandas, Matplotlib, SciPy,
Plotly, Pillow, scikit-image, Jupyter, ipykernel y scikit-learn. No se usa Google Colab, GPU ni PyTorch.

```powershell
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Seleccione el intérprete de `.venv` en VS Code (*Python: Select Interpreter*) y el mismo kernel en el notebook.

## Ejecución

Todo el flujo, en orden y con evidencias (unos 10 minutos en un portátil; la mayor parte es el MLP en Python puro):

```bash
python ejecutar_todo.py                    # descarga el original desde UCI
python ejecutar_todo.py --origen RUTA      # o usa una copia local autorizada del .zip/.txt
```

Paso a paso:

| Paso | Comando | Salidas |
|---|---|---|
| Evidencias del entorno | `python -m src.evidencias` | `evidencias/entorno.json`, `pip_freeze.txt`, `arbol_proyecto.txt` |
| E2 · ETL | `python -m src.etl.etl` | `datos/brutos/`, `datos/procesados/`, `datos/particiones/manifiesto.json`, `resultados/etl/calidad.json` |
| E2 · EDA | `python -m src.etl.eda` | `figuras_resultados/e2_*.png`, `resultados/etl/` |
| Pruebas | `python -m unittest discover -s tests -t . -v` | 28 pruebas: MLP, métricas, ETL, integración |
| E1 · MLP propio | `python -m src.red_desde_cero.entrenar` | `resultados/e1/`, `figuras_resultados/e1_*.png` |
| E3 · MLPClassifier | `python -m src.comparacion.sklearn_mlp` | `resultados/e3/` |
| E3 · Comparación | `python -m src.comparacion.comparar` | `resultados/comparacion/`, `figuras_resultados/e3_*.png` |
| E4 · Prototipo | `python -m src.integracion.pipeline [--umbral 0.3]` | `datos/integracion/analitica.db`, `resultados/integracion/reporte_integracion.md` |
| E4 · Actualización | `python -m src.integracion.demo_actualizacion` | `resultados/integracion/demo/evidencia_actualizacion.json` |
| Cifras del informe | `python -m src.informe.macros` | `informes/fuente_informe/generado/` |
| Informes | `cd informes/fuente_informe && latexmk -xelatex -outdir=.. informe_ejercicios.tex` | `informes/*.pdf` |

Cada paso escribe su registro en `evidencias/logs/`. El notebook [notebooks/recorrido_primera_prueba.ipynb](notebooks/recorrido_primera_prueba.ipynb)
recorre los resultados con *Restart & Run All*.

## Entradas, salidas y reproducibilidad

- **Datos:** Banknote Authentication (V. Lohweg, 2012), UCI 267, DOI 10.24432/C55P57, CC BY 4.0. 1 372 registros, 4 características y clase 0/1.
  La ficha no documenta qué significa cada clase; aquí solo se usan como 0 y 1 (positivo = 1).
- **Original intacto** en `datos/brutos/` con su SHA-256 en `metadatos_fuente.json`; todo lo demás se deriva por código.
- **Semilla** global `20261202` en `configuracion/config.json` (partición); las semillas de los modelos también están ahí.
- **Partición** estratificada 60/20/20 con IDs estables `BN-0001…BN-1372`; el escalado usa solo entrenamiento.
- **Prueba** consultada una vez por modelo y semilla, después de fijar la configuración con validación.
- Para regenerar todo desde cero basta `python ejecutar_todo.py`; los informes toman sus cifras de `informes/fuente_informe/generado/`.

## Estructura

```
configuracion/        parámetros del flujo (config.json)
datos/                brutos/ (original), procesados/, particiones/, integracion/ (SQLite)
src/comun/            rutas, registro, métricas comunes (Python estándar), estilo de figuras
src/etl/              E2: ETL y EDA
src/red_desde_cero/   E1: MLP, verificación de gradientes, entrenamiento, figuras
src/comparacion/      E3: MLPClassifier y comparación pareada
src/integracion/      E4: pipeline SQLite, demostración, diagramas
src/informe/          cifras y tablas del informe generadas desde resultados/
tests/                pruebas unitarias (unittest)
notebooks/            recorrido local de resultados
resultados/           métricas, predicciones, tablas (JSON/CSV)
figuras_resultados/   figuras PNG y SVG
evidencias/           entorno, pip freeze, árbol del proyecto y logs
informes/             PDF y fuente LaTeX
presentaciones/       presentación del anteproyecto (PDF y editable)
referencias/          fuentes de datos y documentación
```

## Autoría y uso de IA

Autor: Clemente Uribe Ortiz. Se usó Claude (Anthropic) como asistente; el detalle de qué se asistió y cómo se
verificó está en la declaración de cada informe.
