# Proyecto final · INFB6052 Herramientas para Ciencia de Datos

**¿Cuándo conviene una capa de clasificación hiperbólica?** Comparación controlada de cabezas euclídeas y de
Poincaré según el grado de jerarquía de los datos ($\delta_{\mathrm{rel}}$) y la dimensión de la representación.

Universidad Tecnológica Metropolitana · Prof. Dr. Ing. Michael Miranda Sandoval · Clemente Uribe Ortiz (trabajo individual).
Continúa el anteproyecto de la Primera Prueba ([`../primera-prueba-infb6052/informes/anteproyecto.pdf`](../primera-prueba-infb6052/informes/anteproyecto.pdf)).

| Documento | Enlace |
|---|---|
| Informe final (PDF) | [informes/proyecto_final.pdf](informes/proyecto_final.pdf) |
| Fuente editable del informe (LaTeX) | [informes/fuente_editable/](informes/fuente_editable/) |
| Protocolo preregistrado (antes de evaluar) | [configuracion/protocolo_preregistrado.md](configuracion/protocolo_preregistrado.md) |
| Configuración única | [configuracion/config.json](configuracion/config.json) |
| Registro de todas las corridas (SQLite) | [datos/registro/corridas.db](datos/registro/corridas.db) |
| Tablas de análisis | [resultados/analisis/](resultados/analisis/) |
| Figuras | [resultados/figuras/](resultados/figuras/) |
| Entorno y logs de ejecución | [evidencias/](evidencias/) |
| Fuentes y alternativa comercial | [referencias/fuentes.md](referencias/fuentes.md) |
| Licencia y procedencia de los datos | [LICENSE-DATOS.md](LICENSE-DATOS.md) |

## Qué hace

1. **Geometría y modelo desde cero en NumPy** (`src/geometria/poincare.py`, `src/modelos/red.py`): mapa $\exp_0$,
   $\log_0$, suma de Möbius, recorte de norma y la regresión logística multinomial de Poincaré de HNN++, todo con
   derivadas escritas a mano y verificadas por diferencias finitas. Un MLP produce $v\in\mathbb{R}^d$ y se compara
   con cuatro cabezas de igual número de parámetros ($dK+K$): euclídea, euclídea con recorte (control), Poincaré y
   Poincaré con recorte.
2. **Datos** (`src/etl/`): un generador con jerarquía ajustable ($\alpha$ mezcla un árbol y una cuadrícula; 27
   clases, 3 superclases, 8 100 imágenes de 16×16 por nivel) y CIFAR-100 oficial con características HOG.
   Validación, partición estratificada sin fuga, estandarización ajustada solo con entrenamiento, manifiestos con
   IDs y SHA-256, y $\delta_{\mathrm{rel}}$ por conjunto.
3. **Protocolo** (`src/experimentos/protocolo.py`): búsqueda de tasa y épocas por cabeza solo con validación →
   selección → evaluación en prueba (20 semillas en sintéticos, 10 en CIFAR-100) → baselines (clase mayoritaria y
   regresión logística). Todo queda en SQLite.
4. **Análisis** (`src/analisis/estadistica.py`): $\Delta$ pareada por semilla, IC 95 % bootstrap, Wilcoxon con
   corrección de Holm, Spearman para H1, bootstrap de la diferencia entre $d=4$ y $d=32$ para H2, y normas,
   colapsos y lotes no finitos para H3.

## Resultado principal

Con un presupuesto de búsqueda igual para todas las cabezas, la de Poincaré **sin** recorte pierde en las 28
condiciones sintéticas (entre 4 y 18 puntos de exactitud) porque casi todos sus puntos quedan pegados al borde
de la bola. **Con** recorte gana a lo más 1,3 puntos, solo con jerarquía alta y $d \ge 16$, y el control euclídeo
con el mismo recorte reproduce y supera esa ganancia (hasta 4,3 puntos). En CIFAR-100 (HOG) se repite el patrón:
la mejor cabeza es el control (0,223 de exactitud con 100 clases, frente a 0,211 de una regresión logística).
En estos datos, la ventaja viene de normalizar la representación y no de la curvatura: antes de adoptar una
cabeza hiperbólica conviene probar el control euclídeo. Detalle e incertidumbre en el informe (secciones 7 y 8).

## Arquitectura

```
config.json ──► src/etl/sintetico.py ─┐                      ┌─► src/etl/delta.py (δ_rel) ─┐
CIFAR-100 ────► src/etl/cifar100.py ──┴─► datos/procesados/*.npz + datos/particiones/*.json │
                 (MD5, HOG, partición)                         │                            ▼
src/geometria/poincare.py ─► src/modelos/red.py ─► src/experimentos/protocolo.py ─► src/integracion/registro_sqlite.py
  (exp₀, ⊕, recorte + derivadas)   (MLP + 4 cabezas, Adam)   (búsqueda → selección → evaluación)   datos/registro/corridas.db
                                                                                                  │ SQL
                                       src/analisis/{estadistica,eda,figuras}.py ◄─────────────────┘
                                                   │
                                       resultados/ ─► src/informe/macros.py ─► informes/proyecto_final.pdf
```

Diagrama completo: [resultados/figuras/arquitectura.png](resultados/figuras/arquitectura.png).

## Entorno

Python 3.12 (probado con 3.12.10 en Windows 10), CPU, sin GPU ni PyTorch: NumPy, SciPy, pandas, Matplotlib,
scikit-image, scikit-learn, Jupyter, SQLite (biblioteca estándar). El entorno real de la ejecución entregada está en
[evidencias/entorno.json](evidencias/entorno.json) y [evidencias/pip_freeze.txt](evidencias/pip_freeze.txt).

```powershell
# Windows (PowerShell), desde proyecto-final-infb6052/
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python --version; python -c "import sys; print(sys.executable)"; python -m pip check
```
```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip check
```

## Reproducir

```bash
python ejecutar_todo.py               # flujo completo: ~1 h en un equipo de 12 hilos lógicos (la mitad es CIFAR-100)
python ejecutar_todo.py --sin-cifar   # solo sintéticos (~20 min)
python ejecutar_todo.py --rapido      # pruebas + demostración reducida (< 1 min)
```

Paso a paso (cada comando escribe su log en `evidencias/logs/`):

```bash
python -m src.evidencias                                    # entorno, pip check, git
python -m unittest discover -s tests -t .                   # 24 pruebas
python -m src.etl.sintetico                                 # calibración del ruido + 7 conjuntos
python -m src.etl.cifar100                                  # descarga oficial (169 MB, MD5), HOG, partición
python -m src.analisis.eda                                  # figuras de EDA y calidad
python -m src.experimentos.protocolo --conjunto sintetico --fase todo
python -m src.experimentos.protocolo --conjunto cifar100  --fase todo
python -m src.analisis.estadistica                          # contrastes, H1, H2, H3
python -m src.analisis.figuras && python -m src.integracion.diagrama
python -m src.informe.macros                                # cifras y tablas del informe
cd informes/fuente_editable && xelatex proyecto_final.tex && xelatex proyecto_final.tex   # o: pwsh -File compilar.ps1
```

Los datos procesados no se versionan: se regeneran con los comandos anteriores, y los SHA-256 de
`datos/particiones/*.json` permiten comprobar que son idénticos. La búsqueda y la evaluación usan
`ProcessPoolExecutor` con 10 procesos y BLAS en un hilo. Con otra cantidad de núcleos cambia el tiempo, pero no los
resultados: cada corrida depende solo de su semilla.

## Demostración funcional (defensa, ~3 min)

```bash
python -m src.experimentos.demo --alpha 1.0 --d 4
```
Entrena las cuatro cabezas con la configuración elegida en validación (2 semillas), registra en
`datos/registro/demo.db`, consulta $\Delta$ con SQL y muestra una comprobación de error: una corrida con
exactitud 1,3 es rechazada por la validación. No modifica la base oficial.

## Pruebas

`tests/test_poincare.py` (propiedades algebraicas, bola cerrada, recorte), `tests/test_gradientes.py`
(diferencias finitas de todos los parámetros de las 4 cabezas, incluida la proyección al borde y la firma del
error de redondeo), `tests/test_etl.py` (δ = 0 en un ultramétrico, monotonía de $\delta_{\mathrm{rel}}$, partición
disjunta y estratificada, validación que detecta no finitos, solapamientos y duplicados),
`tests/test_metricas_y_registro.py` (métricas calculadas a mano, Holm, SQLite con reemplazo, rangos y clave foránea).

## Limitaciones

Un solo extractor (MLP) y un solo descriptor para CIFAR-100 (HOG). En los sintéticos, al aumentar $\alpha$ también
baja la dificultad, por lo que las comparaciones se hacen dentro de cada $\alpha$ y no entre niveles.
Los resultados valen para estos conjuntos, características y presupuesto de búsqueda.
El detalle está en la sección de discusión del informe.

## Autoría y uso de IA

Clemente Uribe Ortiz. Se usó Claude Code (modelo Claude Opus 5.5, Anthropic) como asistente de programación,
ejecución y redacción. La declaración completa, con lo que verificó el estudiante, está en el informe.
