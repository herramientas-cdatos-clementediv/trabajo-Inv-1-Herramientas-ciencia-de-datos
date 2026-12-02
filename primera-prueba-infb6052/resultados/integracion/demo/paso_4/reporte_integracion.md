# Reporte de integración (umbral = 0.3)

Base: `datos/integracion/demo/demo.db` · 1372 observaciones · 5775 predicciones · carga n.º 4

| modelo | corridas | accuracy media | accuracy mínima | precisión media | recall media | FP totales | FN totales |
|---|---|---|---|---|---|---|---|
| baseline | 1 | 0.5564 | 0.5564 | 0.0000 | 0.0000 | 0 | 122 |
| e1_propio | 10 | 0.9996 | 0.9964 | 1.0000 | 0.9992 | 0 | 1 |
| e3_sklearn | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

Observaciones de prueba con al menos un error (sin baseline): 1

- BN-0943 (clase 1): e1_propio falla en 1 semilla(s), p media 0.2619

![Accuracy por modelo](reporte_integracion.png)
