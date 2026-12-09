# Fuentes: literatura, datos y herramientas

Fechas de consulta en formato AAAA-MM-DD. La bibliografía completa, con DOI o arXiv, está en el informe
(`informes/fuente_editable/proyecto_final.tex`).

## Literatura (método)

| Clave | Referencia | Uso en el proyecto |
|---|---|---|
| shimizu2021 | Shimizu, Mukuta y Harada, *Hyperbolic Neural Networks++*, ICLR 2021, arXiv:2006.08210 | Logit de la regresión logística multinomial de Poincaré (`src/modelos/red.py`) |
| ganea2018 | Ganea, Bécigneul y Hofmann, *Hyperbolic Neural Networks*, NeurIPS 2018, arXiv:1805.09112 | Mapas exponencial y logarítmico, suma de Möbius (`src/geometria/poincare.py`) |
| guo2022 | Guo, Wang, Chen y Yu, *Clipped Hyperbolic Classifiers Are Super-Hyperbolic Classifiers*, CVPR 2022, arXiv:2107.11472 | Recorte de norma con radio 1 |
| khrulkov2020 | Khrulkov et al., *Hyperbolic Image Embeddings*, CVPR 2020, doi:10.1109/CVPR42600.2020.00645 | δ relativa = 2δ/diam (`src/etl/delta.py`) |
| gromov1987 | Gromov, *Hyperbolic Groups*, 1987, doi:10.1007/978-1-4613-9586-7_3 | Definición de δ-hiperbolicidad por productos de Gromov |
| mishne2023 | Mishne et al., *The Numerical Stability of Hyperbolic Representation Learning*, ICML 2023 | Límites numéricos cerca del borde; justificación de float64 |
| nickel2017, chami2019, sarkar2011 | Antecedentes | Contexto |
| dalal2005 | Dalal y Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005 | Características HOG de CIFAR-100 |

## Datos

| Fuente | URL | Consulta | Condición |
|---|---|---|---|
| CIFAR-100 | <https://www.cs.toronto.edu/~kriz/cifar.html> | 2026-12-09 | Citar el reporte técnico de Krizhevsky (2009); MD5 publicado `eb9058c3a382ffc7106e4002c42a8d85` |
| Retiro de 80 Million Tiny Images | <https://groups.csail.mit.edu/vision/TinyImages/> | 2026-12-02 | Advertencia ética |

## Herramientas libres

| Herramienta | Documentación o licencia | Consulta |
|---|---|---|
| NumPy | <https://numpy.org/doc/stable/license.html> (licencia de tres cláusulas tipo BSD) | 2026-12-09 |
| SQLite | <https://www.sqlite.org/copyright.html> ("dedicated to the public domain") | 2026-12-09 |
| scikit-image `hog` | <https://scikit-image.org/docs/stable/api/skimage.feature.html> | 2026-12-02 |
| scikit-learn `LogisticRegression` | <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html> (en 1.10, `C` queda obsoleto y se usa `alpha = 1/C`) | 2026-12-09 |
| geoopt (alternativa libre no usada) | <https://github.com/geoopt/geoopt> (optimización riemanniana sobre PyTorch; requiere `pytorch>=2.0.1`) | 2026-12-09 |

## Alternativa comercial por roles (sin precios inventados)

| Rol | Servicio | Modelo de cobro según la página oficial | Consulta |
|---|---|---|---|
| Ingesta y orquestación del ETL | Azure Data Factory: <https://learn.microsoft.com/en-us/azure/data-factory/introduction>; precios: <https://azure.microsoft.com/en-us/pricing/details/data-factory/data-pipeline/> | Por ejecución de actividad y horas de *integration runtime* | 2026-12-09 |
| Base del registro de corridas | Azure SQL Database: <https://learn.microsoft.com/en-us/azure/azure-sql/database/sql-database-paas-overview>; precios: <https://azure.microsoft.com/en-us/pricing/details/azure-sql-database/single/> | Modelo vCore, cómputo aprovisionado o *serverless* | 2026-12-09 |
| Entrenamiento y seguimiento de experimentos | Azure Machine Learning: <https://learn.microsoft.com/en-us/azure/machine-learning/overview-what-is-azure-machine-learning>; precios: <https://azure.microsoft.com/en-us/pricing/details/machine-learning/> | Sin cargo adicional por el servicio; se paga el cómputo y los demás servicios de Azure usados | 2026-12-09 |
| Reportes | Power BI: <https://learn.microsoft.com/en-us/power-bi/fundamentals/power-bi-overview>; precios: <https://www.microsoft.com/en-us/power-platform/products/power-bi/pricing> | Cuenta gratuita y licencias por usuario (Pro, Premium por usuario) o capacidad | 2026-12-09 |
