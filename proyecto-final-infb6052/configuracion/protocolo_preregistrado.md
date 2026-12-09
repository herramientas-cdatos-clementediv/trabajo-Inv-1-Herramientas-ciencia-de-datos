# Protocolo y plan de análisis (fijado antes de evaluar en prueba)

Este archivo se versiona en Git **antes** de ejecutar la fase de evaluación. El commit que lo agrega sirve de registro
de que los criterios no se ajustaron después de ver resultados de prueba. Parámetros numéricos: `config.json`.

## Pregunta
¿Cómo varía la diferencia de exactitud y de pérdida logarítmica en prueba entre una cabeza de clasificación en la bola
de Poincaré y una cabeza euclídea con el mismo número de parámetros (dK + K), sobre el mismo extractor, cuando se
controla la δ-hiperbolicidad relativa (δ_rel) de los datos y la dimensión d de la representación?

## Condiciones
- Sintéticos: α ∈ {0; 0,25; 0,5; 0,625; 0,75; 0,875; 1}; d ∈ {4, 8, 16, 32}; 20 semillas de evaluación.
- CIFAR-100 (características HOG): d ∈ {4, 8, 16, 32}; 10 semillas de evaluación.
- Cabezas: `euclidea` (referencia), `euclidea_recorte` (control: mismo recorte de norma, sin curvatura),
  `poincare` (HNN++ sin recorte), `poincare_recorte` (HNN++ con recorte r = 1).
- Hiperparámetros: tasa ∈ {1e-3, 3e-3, 1e-2} y épocas (1…40 sintéticos; 1…30 CIFAR) elegidas **por conjunto, d y
  cabeza** con validación y 2 semillas de búsqueda; misma grilla y presupuesto para todas las cabezas.

## Cambios respecto del anteproyecto, decididos antes de evaluar
1. **Calibración del ruido** de los sintéticos (σ = 0,15) con una regla fija y solo validación de una regresión
   logística ajena a las cabezas, para evitar el efecto techo observado en el piloto.
2. **Control `euclidea_recorte`**: separa el efecto de normalizar la representación del efecto de la curvatura.
3. **20 semillas en sintéticos** (el anteproyecto pedía al menos 10): con 10, la prueba de Wilcoxon exacta no puede
   bajar de p = 0,002 y ninguna condición sobreviviría a la corrección de Holm sobre 56 contrastes.

## Medidas
Δ_acc(s) = exactitud(cabeza, s) − exactitud(euclidea, s), pareada por semilla s, en prueba. Igual para la pérdida
logarítmica (Δ_log; negativo es mejor para la cabeza). Se informan también F1 macro y exactitud de superclase.

## Contrastes
- Por condición (conjunto, d) y cabeza ∈ {euclidea_recorte, poincare, poincare_recorte}: media de Δ_acc, IC 95 %
  bootstrap percentil (10 000 remuestreos de semillas, semilla 7) y Wilcoxon de rangos con signo bilateral.
- Corrección de Holm por familia: sintéticos = 7 α × 4 d × 3 cabezas = 84 contrastes; CIFAR-100 = 12 contrastes.
- **H1** (Δ aumenta al disminuir δ_rel): Spearman entre δ_rel de centroides y Δ_acc por semilla (7 × 20 puntos) para
  cada d y cada cabeza hiperbólica. A favor si ρ < 0 y p < 0,05 (Holm sobre las 8 combinaciones).
- **H2** (efecto mayor en d bajas): por semilla, promedio de Δ_acc sobre α ≥ 0,5 en d = 4 menos el de d = 32; a favor
  si el IC 95 % bootstrap de esa diferencia queda sobre 0.
- **H3** (sin recorte y con δ_rel alto, más inestabilidad): fracción de puntos con ‖x‖ > 0,99, colapsos y lotes no
  finitos de `poincare` frente a `poincare_recorte`, y en α = 0 frente a α = 1. Colapso: exactitud final de validación
  menor que la mitad de la mediana de su condición. A favor si `poincare` supera a `poincare_recorte` en fracción de
  borde en todas las d y tiene más colapsos o lotes no finitos con α = 0 que con α = 1.

## Criterios de éxito del proyecto (del anteproyecto)
(a) Pasan las pruebas de OE1 (propiedades y diferencias finitas); (b) δ_rel de centroides es no creciente en α y
menor en α = 1 que en α = 0; (c) todas las condiciones se ejecutan con el protocolo y quedan en SQLite; (d) cada
hipótesis recibe una conclusión con su incertidumbre, sea a favor o en contra. No se fija una exactitud objetivo.
