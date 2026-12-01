# SM-CFHR: pronóstico fotovoltaico

SM-CFHR (*Structured Monotone Capacity-Factor Huber Regressor*) es un regresor lineal convexo, implementado solo con NumPy y SciPy, que pronostica la generación de 17 centrales solares colombianas agrupadas en 7 zonas espaciales. Los datos van de enero de 2024 a octubre de 2026 y las capacidades netas, de 9,8 a 388,0 MW. Este sitio recoge el modelo propuesto, el análisis exploratorio de los datos, la evaluación frente a los modelos de referencia y la auditoría de la inferencia estadística.

## Problema

Se pronostica la generación diaria a un día ($D+1$) y a horizontes de 7 a 28 días. La evaluación distingue dos regímenes: transferencia espaciotemporal (`ET`), que deja fuera un grupo de plantas, y pronóstico intraplanta (`IP`). Cada régimen se prueba con y sin variables meteorológicas (Open-Meteo y NOAA GEFSv12) y con tres estrategias de pronóstico: $D+1$, recursiva y directa acumulada.

## Resultados congelados

- Frente a las referencias en energía bruta, `SM-CFHR-Fixed` ($B=0$) obtiene un rango medio de 2,93 sobre 23 en $\mathrm{MAE}_{\mathrm{macro}}$ y gana en 18 de 28 escenarios frente a `Mejor_Bib`. Esta comparación es descriptiva.
- La inferencia es retrospectiva y se hizo sobre las predicciones fuera de muestra congeladas. Tras la corrección de Holm hay diferencias significativas en los 5 escenarios espaciotemporales con clima, y ninguna en los escenarios intraplanta ni en los que no usan clima.
- La configuración fija supera a la optimizada con Optuna en 19 de 28 escenarios y cuesta unas 59 veces menos en tiempo de cómputo.

Lo que estos resultados respaldan es la normalización por capacidad, el marco multihorizonte sin fuga de información y la inferencia alineada con la métrica macro. No respaldan una superioridad del algoritmo frente a los modelos lineales regularizados en factor de capacidad, porque las 22 referencias trabajaron en energía bruta (véase [Limitaciones y reproducibilidad](05_limitaciones_reproducibilidad.md)).

## Recursos

- Dashboard interactivo: <https://dashboard-sm-cfhr.vercel.app/>
- Código y paper: <https://github.com/KrissV89/sm-cfhr>
