---
title: Presentación del proyecto
short_title: Presentación
---

# SM-CFHR: pronóstico fotovoltaico con regresor Huber estructurado y monótono en factor de capacidad

**SM-CFHR** (*Structured Monotone Capacity-Factor Huber Regressor*) es un regresor lineal convexo, implementado solo con NumPy y SciPy, para pronosticar la generación de **17 centrales solares colombianas** (7 zonas espaciales, enero de 2024 a octubre de 2026, capacidades netas entre 9,8 y 388,0 MW). Este sitio reúne el proyecto completo en cuatro partes.

:::{note} Cómo leer este sitio
1. **Modelo propuesto** (este capítulo y el siguiente): problema, formulación y qué se compara.
2. **Análisis exploratorio:** los datos, su calidad y su estructura.
3. **Evaluación de los modelos probados y de SM-CFHR:** 28 configuraciones frente a 22 modelos de referencia.
4. **Auditoría de la inferencia estadística:** qué se puede y qué no se puede afirmar.
:::

## El problema

Se pronostica la generación diaria a un día ($D+1$) y a horizontes subestacionales (7 a 28 días). Se evalúan dos regímenes: **transferencia espaciotemporal** (`ET`, dejando fuera un grupo de plantas) y **pronóstico intraplanta** (`IP`), con y sin variables meteorológicas (Open-Meteo y NOAA GEFSv12), y con tres estrategias: $D+1$, recursiva y directa acumulada.

## Hallazgos principales (resultados congelados)

- Frente a las referencias en energía bruta, `SM-CFHR-Fixed` ($B=0$) tiene rango medio 2,93 de 23 en $\mathrm{MAE}_{\mathrm{macro}}$ y gana de forma descriptiva en 18 de 28 escenarios frente a `Mejor_Bib`.
- La inferencia es **retrospectiva**: sobre las predicciones fuera de muestra congeladas hay diferencias significativas tras Holm en los 5 escenarios espaciotemporales con clima, y ninguna en intraplanta ni sin clima.
- La configuración fija supera a la optimizada con Optuna en 19 de 28 escenarios, con un coste computacional unas 59 veces menor.
- El aporte sólido es la normalización por capacidad, el marco multihorizonte sin fuga y la inferencia alineada con la métrica macro. No se afirma superioridad algorítmica frente a los lineales regularizados en factor de capacidad (véase el capítulo de limitaciones).

## Recursos

- Dashboard interactivo: <https://dashboard-sm-cfhr.vercel.app/>
- Código y paper: <https://github.com/KrissV89/sm-cfhr>
