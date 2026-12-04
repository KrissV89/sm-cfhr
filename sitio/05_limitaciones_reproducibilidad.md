# Limitaciones y reproducibilidad

## Limitaciones del estudio

- **Diferencia de representación entre pipelines:** las 22 referencias operaron en energía bruta ($\text{kWh}$), por lo que la comparación evalúa sistemas completos sin aislar el efecto de la normalización por capacidad frente al del algoritmo.
- **Mismo contexto geográfico y dependencia temporal/espacial:** cohorte única de 17 centrales fotovoltaicas colombianas ($G=7$ conglomerados espaciales), sin conjuntos externos no solares; los 28 escenarios comparten plantas y ventanas, por lo que no son independientes.
- **Reutilización adaptativa del panel y selección retrospectiva:** se reutilizó el panel histórico de enero de 2024 a octubre de 2026 sin validación prospectiva independiente; la inferencia posterior (`v2.0.0`) y la selección *ex post* de `Mejor_Bib` son retrospectivas.
- **Limitaciones de extrapolación en `ET`:** la central evaluada aporta su historial causal previo al origen (`cf30`, `cf7`, `cf1`), por lo que `ET` no equivale a predicción *zero-shot*.
- **Restricciones del estimador y cobertura:** la pérdida de Huber no protege frente a puntos de apalancamiento en las covariables, y los intervalos conformes temporales subcubren bajo deriva entre bloques ($83{,}24\%$ para un nominal de $90\%$).
- **Alcance de las conclusiones:** la superioridad se demuestra solo en los 5 escenarios espaciotemporales con clima; en los otros 23 no hay superioridad demostrada, y en 10 el error es mayor que el de la mejor referencia (hasta $+24{,}24\%$ frente a k-NN en `DirectoSinClima_intraplanta_28d`). Detalle en [Dónde es superior y dónde no](intro.md).
- **Capacidad instalada fija dentro del horizonte:** la normalización usa la capacidad conocida en el origen y la mantiene en todo el horizonte, para no usar información futura (una prueba comprueba que inflar la capacidad posterior al origen no cambia las predicciones). Después de una ampliación, el modelo reconvierte con la capacidad anterior y tiende a subestimar la energía; 6 de las 17 plantas cambian de capacidad en el periodo.

## Reproducibilidad

- **Nivel A (reanálisis verificable):** recalcula métricas, tablas e inferencia desde las predicciones fuera de muestra congeladas en `resultados/evaluacion_ashr_oof/`, sin reentrenar modelos.
- **Nivel B (reproducción completa):** parte de las fuentes primarias (XM, Open-Meteo, NOAA GEFSv12), sujeta a sus licencias. Los datos brutos y los 28 CSV de referencia no se publican en GitHub por términos de redistribución y tamaño, por lo que cualquier usuario externo sin acceso local a esos archivos solo puede ejecutar el Nivel A y las pruebas unitarias.

```bash
git clone https://github.com/KrissV89/sm-cfhr.git
cd sm-cfhr
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-build-isolation --no-deps
python -m sm_cfhr.cli report
```

## Cuadernos y scripts de entrenamiento

- **Cuadernos principales (Nivel A):** en [`notebooks/actuales/`](https://github.com/KrissV89/sm-cfhr/tree/main/notebooks/actuales) (`01_analisis_exploratorio_datos.ipynb`, `02_entrenamiento_y_protocolo_oof.ipynb`, `evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb`).
- **Cuadernos originales del benchmark $D+1$ (`37`–`42`):** en [`notebooks/experimentos/`](https://github.com/KrissV89/sm-cfhr/tree/main/notebooks/experimentos), conservados con sus salidas ejecutadas para las 22 referencias en $D+1$.
- **Entrenamientos multihorizonte y OOF completos:** los 24 escenarios multihorizonte de referencia y la evaluación OOF completa de `SM-CFHR` (`Fixed` y `HPO`) se ejecutaron mediante scripts Python dedicados (`scripts/evaluacion/produccion_multihorizonte*.py`, `scripts/ejecutar_oof_paralelo.py` y `scripts/evaluacion/ejecutar_revision_independiente_v2.py`).

Licencia del software: PolyForm Noncommercial 1.0.0. Los datos externos conservan sus licencias.
