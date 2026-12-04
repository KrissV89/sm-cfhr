# SM-CFHR: pronóstico fotovoltaico

**Jesús David Arévalo Montilla y Enmanuel David Diaz Molinares**  
Departamento de Matemáticas y Ciencia de Datos, Programa de Ciencia de Datos, Universidad del Norte, Barranquilla, Colombia

SM-CFHR (*Structured Monotone Capacity-Factor Huber Regressor*) es un regresor lineal convexo, implementado solo con NumPy y SciPy, que pronostica la generación diaria de 17 centrales solares colombianas agrupadas en 7 zonas espaciales (enero de 2024 a octubre de 2026; capacidades netas entre 9,8 y 388,0 MW).

## Problema y motivación

El pronóstico determinístico en una flota solar real enfrenta diferencias de escala de hasta $39{,}6\times$ entre plantas, episodios operativos atípicos y degradación de los pronósticos numéricos del tiempo (NWP) con el horizonte. Se pronostica la generación a un día ($D+1$) y a horizontes de 7 a 28 días bajo dos regímenes: transferencia espaciotemporal (`ET`), que deja fuera un grupo espacial completo, y pronóstico intraplanta (`IP`). Cada régimen se evalúa con y sin variables meteorológicas (Open-Meteo y NOAA GEFSv12) y con tres estrategias: $D+1$, recursiva y directa acumulada (28 escenarios en total).

## Resultados principales

- Frente a 22 referencias entrenadas en energía bruta ($\text{kWh}$), `SM-CFHR-Fixed` ($B=0$) obtiene un rango medio de 2,93 sobre 23 en $\mathrm{MAE}_{\mathrm{macro}}$ y gana descriptivamente en 18 de 28 escenarios frente a `Mejor_Bib` (16 de 28 en factor de capacidad adimensional $\mathrm{MAE}_{\mathrm{CF,macro}}$, rango 4,00 sobre 23).
- La inferencia es retrospectiva sobre las predicciones fuera de muestra congeladas. Frente a `Mejor_Bib`, la diferencia es significativa tras la corrección de Holm solo en los 5 escenarios espaciotemporales con clima; el detalle está en la sección siguiente.
- La configuración fija supera a la optimizada con Optuna (`SM-CFHR-HPO`, $B=25$) en 19 de 28 escenarios y cuesta unas 59 veces menos en tiempo de cómputo.

## Dónde es superior y dónde no

Se usan tres pruebas sobre $\mathrm{MAE}_{\mathrm{macro}}$ (cuaderno [Auditoría estadística](auditoria_inferencia_estadistica.ipynb)):

- **DM-HLN + Holm:** ¿es SM-CFHR mejor que `Mejor_Bib` en ese escenario? Se supera con $p_{\mathrm{Holm}} < 0{,}05$ y error menor.
- **SPA (Hansen):** ¿alguna de las 22 referencias es mejor que SM-CFHR? Se supera si no se rechaza ($p \ge 0{,}05$).
- **MCS (Hansen, $\alpha = 0{,}10$):** ¿está SM-CFHR en el conjunto de los mejores entre 23 modelos?

**Superior (las tres pruebas a la vez): los 5 escenarios espaciotemporales con clima.**

| Escenario | $p_{\mathrm{Holm}}$ vs `Mejor_Bib` (Lasso) | SPA $p$ | MCS |
|---|---|---|---|
| `D1_espaciotemporal_cinco_variables` | $1{,}5\times10^{-23}$ | 1,000 | único superviviente |
| `RecGEFSv12_espaciotemporal_7d` | $2{,}0\times10^{-18}$ | 1,000 | único superviviente |
| `RecGEFSv12_espaciotemporal_14d` | $1{,}9\times10^{-12}$ | 1,000 | único superviviente |
| `RecGEFSv12_espaciotemporal_21d` | $1{,}1\times10^{-6}$ | 1,000 | dentro (2 supervivientes) |
| `RecGEFSv12_espaciotemporal_28d` | $5{,}2\times10^{-6}$ | 1,000 | dentro (2 supervivientes) |

A 21 y 28 días el tamaño muestral efectivo está cerca del umbral de 30 ($T_{\mathrm{eff}} = 31{,}35$ y $30{,}82$) con solo 7 zonas: esos dos resultados son los más frágiles.

**Competitivo, sin superioridad demostrada: 13 escenarios.** Tiene menor error que `Mejor_Bib`, pero la diferencia no es significativa. En 27 de 28 escenarios sigue dentro del MCS.

**Peor que la mejor referencia: 10 escenarios, 9 de ellos intraplanta.** Las mayores diferencias son frente a k-NN en `DirectoSinClima_intraplanta_28d` ($+24{,}24\%$ de MAE) y `_21d` ($+22{,}69\%$), sin significancia tras Holm. SPA detecta una referencia mejor en 4 escenarios: `D1_intraplanta_cinco_variables`, `DirectoSinClima_espaciotemporal_7d`, `DirectoSinClima_intraplanta_14d` y `RecGEFSv12_intraplanta_28d`; en el primero, SM-CFHR queda además fuera del MCS. En intraplanta sin clima conviene una referencia local (k-NN, BayesianRidge).

Estos resultados respaldan la normalización por capacidad, el marco multihorizonte sin fuga de información y la inferencia alineada con la métrica macro. No demuestran superioridad del algoritmo frente a modelos lineales regularizados en factor de capacidad, porque las 22 referencias trabajaron en energía bruta (véase [Limitaciones y reproducibilidad](05_limitaciones_reproducibilidad.md)).

## Cómo navegar el libro

1. [Modelo propuesto](01_modelo.md): formulación matemática, pérdida de Huber, restricciones de monotonía y estrategias de horizonte.
2. [Análisis exploratorio de datos](01_analisis_exploratorio_datos.ipynb): cobertura, factor de capacidad, anomalías operativas y meteorología de las 17 plantas.
3. [Entrenamiento y protocolo experimental](02_entrenamiento_y_protocolo_oof.ipynb): algoritmos, validación causal anidada, telemetría de entrenamiento OOF y búsqueda Optuna.
4. [Evaluación de los modelos](evaluacion_cientifica_ashr_oof.ipynb): resultados fuera de muestra en los 28 escenarios frente a las 22 referencias y comparación Fixed/HPO.
5. [Auditoría estadística](auditoria_inferencia_estadistica.ipynb): reconciliación de `MAE_macro`, pruebas DM-HLN-HAC, corrección de Holm, SPA y MCS.
6. [Limitaciones y reproducibilidad](05_limitaciones_reproducibilidad.md): alcance del estudio y niveles de reproducción.

## Recursos

- Dashboard interactivo: <https://dashboard-sm-cfhr.vercel.app/>
- Código y manuscrito científico: <https://github.com/KrissV89/sm-cfhr>
