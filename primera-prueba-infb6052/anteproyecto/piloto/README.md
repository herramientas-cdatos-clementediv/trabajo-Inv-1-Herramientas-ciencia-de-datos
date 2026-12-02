# Piloto de factibilidad del anteproyecto (antecedente)

Código y resultados del piloto citado en la sección «Validación» del anteproyecto. **No es parte de los ejercicios E1–E4**
ni del stack del curso: usa PyTorch y se ejecutó durante la formulación en un entorno de desarrollo remoto, con
asistencia de IA. Debe reproducirse en el computador propio antes de usarse como evidencia.

```bash
python -m pip install torch torchvision scipy numpy matplotlib   # fuera del requirements.txt del curso
python src/piloto.py --dataset sintetico --alphas 0 0.5 0.75 1 --dims 2 16 --semillas 3 --epocas 12 --salida resultados
python src/analizar.py resultados resultados
```

Resultados guardados: `resultados/resultados_sintetico.csv` (72 corridas), `resumen.json`, `delta_rel.json`, `pruebas.json` y `corrida.log`.
