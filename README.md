# Geometría de la representación y estructura jerárquica de los datos

**Evaluación de redes neuronales en la bola de Poincaré frente a redes euclídeas de capacidad equivalente**

Trabajo de Investigación 1 — Herramientas de Ciencia de Datos
Universidad Tecnológica Metropolitana · Ingeniería Civil en Ciencia de Datos · 2026

Autor: Clemente Uribe Ortiz

## Resumen

Muchos datos tienen estructura jerárquica (taxonomías, ontologías, clases organizadas en superclases). En un árbol, el número de nodos crece exponencialmente con la profundidad, mientras que el volumen del espacio euclídeo crece solo de forma polinomial. El espacio hiperbólico, cuyo volumen crece exponencialmente con el radio, puede alojar jerarquías con baja distorsión incluso en pocas dimensiones.

Este proyecto propone caracterizar de forma sistemática **cuándo conviene la geometría hiperbólica**: cómo varía la ventaja de una red en la bola de Poincaré frente a una red euclídea con el mismo número de parámetros, al controlar el grado de jerarquía de los datos (medido con la δ-hiperbolicidad relativa) y la dimensión de la representación.

## Pregunta de investigación

¿De qué manera varía la diferencia de desempeño y de estabilidad numérica entre una red neuronal en la bola de Poincaré y una red euclídea de capacidad equivalente cuando se controla el grado de jerarquía de los datos (δ-hiperbolicidad relativa) y la dimensión de la representación?

## Objetivos específicos

1. Implementar y verificar las operaciones de la bola de Poincaré (suma de Möbius, mapas exponencial y logarítmico, capa lineal hiperbólica y descenso de gradiente riemanniano).
2. Construir un generador de datos sintéticos con grado de jerarquía ajustable, caracterizado por su δ-hiperbolicidad relativa.
3. Comparar perceptrones multicapa euclídeos e hiperbólicos con igual número de parámetros, en distintos niveles de jerarquía y dimensión, midiendo exactitud, distorsión y estabilidad numérica.
4. Contrastar los patrones observados en un conjunto real con jerarquía conocida (CIFAR-100).

## Hipótesis

La ventaja de la red hiperbólica aumenta a medida que los datos se parecen más a un árbol y es mayor en dimensiones bajas; en datos sin jerarquía no hay ventaja y aumenta la inestabilidad numérica.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `proyecto.pdf` | Documento del proyecto: formulación del problema, estado del arte, marco teórico, diseño metodológico y planificación. |
| `Redes neuronales hiperbólicas.pptx` | Presentación del proyecto. |

**Palabras clave:** geometría hiperbólica, bola de Poincaré, redes neuronales hiperbólicas, δ-hiperbolicidad, aprendizaje de representaciones, datos jerárquicos.
