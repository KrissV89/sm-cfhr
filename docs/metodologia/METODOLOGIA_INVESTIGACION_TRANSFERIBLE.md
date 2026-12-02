# Metodología de Investigación Transferible — Reconstrucción Retrospectiva (`InvML` / `SM-CFHR`)

> **Propósito:** Recuperar, auditar y formalizar el conocimiento metodológico acumulado durante la investigación de pronóstico fotovoltaico (`InvML` $\rightarrow$ `SM-CFHR`), distinguiendo hechos verificados, decisiones históricas, justificaciones retrospectivas, errores corregidos y prácticas transferibles al proyecto **SOBUSA** (predicción de demanda, simulación discreta de transporte y evaluación de políticas de despacho).  
> **Naturaleza del documento:** Auditoría retrospectiva de solo lectura. **No** ejecuta entrenamientos ni modifica repositorios, configuraciones, particiones o resultados históricos.

---

## 1. Resumen ejecutivo

Entre el **14 y el 24 de noviembre de 2026**, la investigación pasó de un análisis exploratorio con fuga de datos y modelos genéricos sobre generación eléctrica en $\text{kWh/día}$ a una familia estructurada, adimensional y verificada formalmente (`SM-CFHR`, *Structured Monotone Capacity-Factor Huber Regressor*). El recorrido dejó **dos lecciones metodológicas centrales** más allá del algoritmo final:

1. **La ganancia empírica principal provino de la formulación física y estadística del problema, no de la complejidad algorítmica.** Normalizar por capacidad instalada en factor de capacidad adimensional ($CF \in [0,1]$), usar pérdida simétrica de Huber escalada por MAD, diferenciar la regularización $L_2$ entre memoria operativa y meteorología NWP, e imponer monotonicidad física ($\theta_{\mathrm{cf30}} \ge 0,\;\theta_{\mathrm{rad}} \ge 0$) aportaron la mayor parte de la mejora observada. En contraste, los mecanismos complejos probados en el camino —localidad gaussiana en 17 dimensiones (`R-ILWR-PA v3`), pérdida asimétrica en rollouts recursivos, EM acoplado en escala (`StudentT_ARD`), splines sin estructura en muestras cortas, y selectores internos adaptativos (`ASHR v1/v2`)— no produjeron ventajas estadísticamente defendibles frente a la configuración fija parsimoniosa (`Fijo_Lineal_Mono`) o fallaron bajo pruebas de estrés.
2. **El proceso de auditoría continua fue tan decisivo como el diseño de modelos.** Las auditorías detectaron y corrigieron fugas de preprocesamiento fuera de pliegues, desalineaciones de orígenes entre particiones (`83,004` vs `91,134 kWh`), falta de equivarianza de escala en $y$, inversiones de rango de complejidad en selectores CV, y errores de atribución bibliográfica. Al mismo tiempo, la auditoría retrospectiva confirma que **la evaluación OOF definitiva de `SM-CFHR` (`Fixed` + `HPO`) sobre los 28 escenarios oficiales aún no ha sido ejecutada**: toda la evidencia actual de `SM-CFHR` / `ASHR` proviene de bloques de desarrollo `D1`–`D3` (`EXPLORATORIO_DESARROLLO`).

---

## 2. Alcance de la auditoría

| Dimensión | Alcance incluido | Exclusiones explícitas |
|---|---|---|
| **Repositorios inspeccionados** | 1. `C:\Users\Enma\Desktop\FUUUN =)\InvML` (`86` commits, HEAD `73634ce`, tags `rilwr-pa-v3-protocol`, `sm-cfhr-oof-v1.0`, `sm-cfhr-oof-v1.1`).<br>2. `C:\Users\Enma\Desktop\FUUUN =)\sm-cfhr` (`6` commits, HEAD `316f223`, tag `v1.0.3-polyform`). | Ningún entrenamiento ejecutado, ningún notebook re-ejecutado, ningún script de evaluación corrido, ninguna modificación a `InvML`, `sm-cfhr` o **SOBUSA**. |
| **Artefactos auditados** | Código en `src/` y `scripts/evaluacion/`, protocolos e informes en `docs/`, configuraciones en `experiments/`, resultados CSV/JSON en `resultados/`, pruebas en `tests/`, formalización Lean 4 en `sm-cfhr/formal/sm_cfhr_lean/`, y manuscrito en `sm-cfhr/docs/paper_sm_cfhr/`. | Logs privados externos al repositorio (bitácoras locales de sesión `*.jsonl` citadas en `docs/continuidad/02_CRONOLOGIA.md`) no residen en el disco del repositorio y se marcan como no verificables directamente. |
| **Convenciones epistémicas** | Etiquetado explícito de decisiones: **[DECISIÓN HISTÓRICA]**, **[JUSTIFICACIÓN RETROSPECTIVA]**, **[HIPÓTESIS RECONSTRUIDA]**. | Etiquetado explícito de evidencia: **Verificado directamente**, **Respaldado documentalmente**, **Inferido**, **Contradictorio**, **No verificable**. |

---

## 3. Fuentes utilizadas

| Tipo de fuente | Rutas principales verificadas | Nivel de comprobación |
|---|---|---|
| **Historial Git** | `InvML` (`86` commits: `b8a73b6` a `73634ce`; 3 tags) y `sm-cfhr` (`6` commits: `afe70a0` a `316f223`; 1 tag). | **Verificado directamente** |
| **Código fuente de modelos** | `InvML/src/original_model.py`, `src/rilwr_pa.py`, `src/prototipos_mecanismos.py`, `src/modelo_aditivo_huber.py`, `src/adaptive_structured_huber.py`, `scripts/evaluacion/modelo_cf_brh.py`, `scripts/evaluacion/produccion_multihorizonte.py`, `sm-cfhr/src/sm_cfhr/estimator.py`, `sm-cfhr/src/ashr_oof_pipeline/optimizacion_hiperparametros.py`. | **Verificado directamente** |
| **Configuración congelada y protocolos** | `InvML/experiments/config_ashr_congelada.json`, `docs/investigacion/PROTOCOLO_BENCHMARK_PRODUCCION_COMUN.md`, `docs/investigacion/PROTOCOLO_EVALUACION_D1_COMUN.md`. | **Verificado directamente** |
| **Informes técnicos de fase** | `INFORME_FINAL_R_ILWR_PA_V3.md`, `INFORME_EXPERIMENTO_DIAGNOSTICO_MECANISMOS.md`, `INFORME_DESARROLLO_COMPETITIVO_MODELO.md`, `INFORME_ARQUITECTURA_MULTIMODO_ASHR.md`, `INFORME_AUDITORIA_SELECTOR_ASHR.md`, `INFORME_AUDITORIA_FINAL_ADAPTATIVIDAD_Y_CONGELAMIENTO_ASHR.md`, `INFORME_AUDITORIA_OOF_Y_PREPARACION_ASHR.md`, `INFORME_PREFLIGHT_FINAL_ASHR.md`, `FUNDAMENTACION_12_MODELOS_CUSTOM.md`. | **Verificado directamente** |
| **Resultados cuantitativos en disco** | `resultados/evaluacion_cf_brh/resumen_cf_brh_28_escenarios.csv`, `resultados/evaluacion_rilwr_pa_v3/`, `resultados/diagnostico_mecanismos/`, `resultados/desarrollo_competitivo/`, `resultados/arquitectura_multimodo/`, `resultados/auditoria_selector_ashr/`, `resultados/auditoria_final_adaptatividad/`, `resultados/crnm_prototipo/`. | **Verificado directamente** |
| **Auditoría de benchmarks y Lean 4** | `sm-cfhr/docs/paper_sm_cfhr/AUDITORIA_22_BENCHMARKS.md`, `sm-cfhr/formal/sm_cfhr_lean/` (`26` teoremas, `0 sorry`). | **Verificado directamente** / **Respaldado documentalmente** |
| **Notebooks legacy y sesiones privadas** | `InvML/notebooks/legacy/actuales/24..27` (`CRNM`, `TWE`, `ARPR`, `EWT-M5`), `docs/continuidad/02_CRONOLOGIA.md`, bitácoras locales de sesión (`*.jsonl`). | **Respaldado documentalmente** / **No verificable** (JSONL privados ausentes en repo) |

---

## 4. Estado científico de la investigación

| Componente / Fase | Estado actual | Carácter de la evidencia |
|---|---|---|
| **Banco de 22 benchmarks oficiales (28 escenarios)** | **Completado** (`9` bibliotecas + `12` custom residuales + `MM30`) | **Benchmark histórico de referencia** sobre `D+1`, `Rec 7–28d`, `Dir 7–28d`, `Rec GEFSv12 7–28d`. |
| **`CF-BRH` (28 escenarios + auditoría de fuga)** | **Completado** (`resultados/evaluacion_cf_brh/`) | **Exploratorio / comparativo** sobre el mismo panel solar examinado previamente. |
| **`R-ILWR-PA v3` (28 escenarios + ablación + 3 externos)** | **Completado y evaluado** (`rilwr-pa-v3-protocol`) | **Exploratorio** en solar; **Independiente** en 3 externos (`R3` no cumplido; colapso en `uci_492`). |
| **Diagnóstico de mecanismos y `SAHR` (A–F)** | **Completado** (`resultados/diagnostico_mecanismos/`, `desarrollo_competitivo/`) | **Exploratorio (`EXPLORATORIO_DESARROLLO`)** en bloques `D1`–`D3` + 3 externos ya examinados. |
| **Desarrollo y auditorías de `ASHR` (`v1`, `v2`, `Fijo_Lineal_Mono`)** | **Completado** (`arquitectura_multimodo/`, `auditoria_selector_ashr/`, `auditoria_final_adaptatividad/`) | **Exploratorio (`EXPLORATORIO_DESARROLLO`)** en 8 escenarios (`D+1` y `Rec14d` `D1`–`D3`). |
| **Congelamiento pre-OOF y preflight (`v1.0` / `v1.1`)** | **Completado** (`sm-cfhr-oof-v1.1`, `47/47` pruebas `PASS`, `GO TÉCNICO`) | **Verificación de software y protocolo** (sin ejecución OOF definitiva). |
| **Formalización Lean 4 y publicación `v1.0.3-polyform`** | **Completado** (`26` teoremas, `0 sorry`, manuscrito `42` pp., `75` citas auditadas) | **Verificación formal de propiedades matemáticas** + auditoría editorial. |
| **Evaluación OOF definitiva de `SM-CFHR` (`Fixed` + `HPO`)** | **NO EJECUTADO** (`resultados/evaluacion_ashr_oof/` inexistente en `InvML`) | **Pendiente.** Ninguna afirmación confirmatoria de `SM-CFHR` en los 28 escenarios OOF está respaldada aún. |
| **Dashboard Dash en vivo y aval docente externos** | **No verificable en entorno / Pendiente académico** | `dash` ausente en `solarpv-eda`; aval de alcance solar declarado como pendiente en preflight. |

---

## 5. Cronología reconstruida

| Fecha local | Hito / Decisión | Evidencia (commits / tags / docs) | Comprobación |
|---|---|---|---|
| **2026-11-14** | EDA inicial, corrección de inconsistencias de unidades/ERA5, reformulación sobre generación observada XM; primeras búsquedas sistemáticas en WoS e IEEE y revisión PICO 2026. | Commits `b8a73b6`..`c639bdb` (`InvML`). | **Verificado directamente** |
| **2026-11-15** | Benchmark espacial inicial (sin mejora frente a Ridge); giro a pronóstico `D+1` con `K1` (`ModeloAnomalias`); ampliación a 17 plantas y selección inicial de `W1` (`RegresionLocal`). | `docs/continuidad/02_CRONOLOGIA.md`, notebooks `01`–`19`. | **Respaldado documentalmente** |
| **2026-11-16 – 17** | Integración de robustez, incertidumbre, Jupyter Book y dashboard; renombrado `K1` $\rightarrow$ `RLAC` y `W1` $\rightarrow$ `IWLAR`; limpieza de metadiscurso en manuscrito inicial. | Commits `38325bc`, `9e61af1`. | **Verificado directamente** |
| **2026-11-18 – 19** | Evaluación paralela de candidatos; **auditoría de protocolo diario** (`dc7bbad`) y **corrección de fuga de preprocesamiento dentro de pliegues** (`abe4487`); consolidación del benchmark común de `12` modelos custom vs `9` bibliotecas (`2c15f26`, `94fbbe6`). | Commits `0a45883`..`94fbbe6`. | **Verificado directamente** |
| **2026-11-22 (a)** | Formulación y evaluación de `CF-BRH` en los `28` escenarios + ablación + manuscrito Springer (`50` pp.). Primera demostración fuerte del espacio adimensional $CF$. | Commits `295b0e4`..`80ec374`. | **Verificado directamente** |
| **2026-11-22 (b)** | Congelamiento prospectivo de `R-ILWR-PA v3` (100 % NumPy/SciPy); evaluación en 28 escenarios + ablación + 3 externos: la ablación demuestra que la localidad ($h \le 3$) perjudica en 4/4 escenarios y v3 falla en `uci_492` por falta de equivarianza de escala. | Commit `cae2e98`, tag `rilwr-pa-v3-protocol`, `INFORME_FINAL_R_ILWR_PA_V3.md`. | **Verificado directamente** |
| **2026-11-22 – 23** | Experimento diagnóstico de mecanismos (`prototipos_mecanismos.py`), desarrollo de `SAHR` A–F (`modelo_aditivo_huber.py`), arquitectura multimodo `ASHR` (`adaptive_structured_huber.py`), auditoría de `MM30` en `Rec14d`, auditoría de selector `v1 -> v2`, y auditoría final de adaptatividad/parsimonia que recomienda **Opción C: `Fijo_Lineal_Mono` (`SM-CFHR`)**. | Informes en `docs/investigacion/` y resultados en `resultados/`. | **Verificado directamente** |
| **2026-11-23** | Congelamiento `SM-CFHR / ASHR v1.0` (`d71bba1`, `sm-cfhr-oof-v1.0`) y `v1.1` (`73634ce`, `sm-cfhr-oof-v1.1`, rollout HPO causal exacto, preflight `47/47 PASS`); creación de repo público `KrissV89/sm-cfhr` (`afe70a0`). | Commits `d71bba1`, `73634ce`, `afe70a0`. | **Verificado directamente** |
| **2026-11-23 – 24** | Formalización Lean 4 (`26` teoremas, `0 sorry`), auditoría bibliográfica (`75` citas), reconstrucción de estado del arte y auditoría científica correctiva de 12 puntos sobre `main.pdf` (`42` pp.). | Commits `b2c21a0`..`316f223` (`sm-cfhr`), tag `v1.0.3-polyform`. | **Verificado directamente** |

---

## 6. Evolución de hipótesis

1. **[DECISIÓN HISTÓRICA] H1 (14–15 nov): Modelado directo en $\text{kWh}$ con variables meteorológicas.** *Resultado:* En plantas heterogéneas (capacidades muy distintas), los errores de plantas grandes dominan y los modelos espaciales no superan a Ridge/línea base.
2. **[DECISIÓN HISTÓRICA] H2 (15–19 nov): Modelado de residuos $y - \bar{y}^{(30)}$ en $\text{kWh}$ + localidad ponderada (`RLAC`/`IWLAR` y 12 custom).** *Resultado:* Mejora intraplanta cuando hay clima (`WCFC = 57,457.5 kWh`), pero falla en transferencia espaciotemporal (`ET`) porque el residuo en $\text{kWh}$ conserva la escala de capacidad de cada planta.
3. **[DECISIÓN HISTÓRICA] H3 (22 nov): Normalización física adimensional por Factor de Capacidad ($CF = y / (24{,}000 \cdot \mathrm{cap\_MW})$) + mezcla Bayesiano/Huber (`CF-BRH`).** *Resultado:* Salto masivo en `D+1 ET + clima` (`60,299.5` vs `76,830.9 kWh` de `Lasso`, `-21.5 %`). Limitación: `CF-BRH` delegaba en `sklearn` y mezclaba dos regresores ad-hoc.
4. **[DECISIÓN HISTÓRICA] H4 (22 nov): Regresión local robusta de Huber anclada a prior global (`R-ILWR-PA v3`, 100 % NumPy/SciPy).** *Resultado:* Falla en `IP` (puestos `20/23`–`23/23` por $p=17$ y muestra corta $n \approx 500$); la ablación demuestra que el límite global ($h = 10^6$) vence al local en 4/4 escenarios.
5. **[DECISIÓN HISTÓRICA] H5 (22–23 nov): Diagnóstico aislado de mecanismos (equivarianza MAD, Student-t ARD, monotonicidad, pérdida asimétrica, Kalman causal).** *Resultado:* Se descartan asimetría (deriva de sesgo) y `StudentT_ARD` crudo (colapso bajo atípicos); se validan Huber simétrico MAD + monotonicidad + $L_2$ estructurada.
6. **[DECISIÓN HISTÓRICA] H6 (23 nov): Unificación aditiva con splines, interacciones y selector multimodo (`SAHR` $\rightarrow$ `ASHR v1/v2`).** *Resultado:* Tras corregir errores del selector (`v1 -> v2`), la auditoría estadística demuestra que el selector no supera significativamente a `Fijo_Lineal_Mono` en 24/24 pruebas (`p_holm >= 0.2816`) y cuesta `4.8x–24x` más.
7. **[DECISIÓN HISTÓRICA] H7 (23–24 nov): Parsimonia estructurada (`Fijo_Lineal_Mono` / `SM-CFHR`).** *Hipótesis vigente pendiente de confirmación OOF:* una formulación lineal en $CF$ con pérdida Huber equivariante MAD, $L_2$ diferenciada por familias y monotonicidad física concentra la ganancia real con mínimo riesgo de sobreajuste.

---

## 7. Evolución de los modelos

```mermaid
flowchart LR
    G1["Gen 1: K1 / W1<br/>(RLAC / IWLAR)<br/>Residuo kWh + Localidad"] --> G2["Gen 2: 12 Custom D+1/MH<br/>(WCFC, RARC, KLAC, ELAC...)<br/>Residuo kWh + Wrapper sklearn/xgb"]
    G2 --> G3["Gen 3: CF-BRH<br/>Normalización CF +<br/>BayesianRidge/Huber + Damping"]
    G3 --> G4["Gen 4: R-ILWR-PA v3<br/>NumPy puro, MM-IRLS local +<br/>Prior global (Descartado en ablación)"]
    G4 --> G5["Gen 5: Prototipos Mecanismos<br/>GlobalHuber, StudentT-ARD,<br/>AsymMonoHuber, Kalman causal"]
    G5 --> G6["Gen 6a: SAHR / ASHR v1-v2<br/>Splines + Interacciones +<br/>Selector CV con parsimonia"]
    G6 --> G7["Gen 6b: SM-CFHR (Fijo_Lineal_Mono)<br/>Configuración fija congelada +<br/>HPO TPE opcional + Lean 4"]
```

---

## 8. Diseño experimental

- **Panel solar principal:** `17` plantas fotovoltaicas colombianas agrupadas en `7` grupos geográficos (`base_planta_dia.csv`), con datos de generación XM (`2024–2026`), pronósticos `D+1` de Open-Meteo (`Previous Runs`) y pronósticos multihorizonte de `NOAA GEFSv12` (`7, 14, 21, 28` días).
- **Los 28 escenarios oficiales:**
  - **Suite `D+1` (`4` escenarios):** `{espaciotemporal (ET), intraplanta (IP)} × {con 5 variables + 5 anomalías, sin meteorología}`, unidad `kWh/día`.
  - **Suite `Rec sin clima` (`8` escenarios):** `{ET, IP} × {7, 14, 21, 28 días}`, despliegue recursivo causal actualizando `media30/media7/kwh_D` con predicciones previas.
  - **Suite `Dir sin clima` (`8` escenarios):** `{ET, IP} × {7, 14, 21, 28 días}`, objetivo acumulado $y_H = \sum_{\ell=1}^H y_{t+\ell}$ en `kWh` totales (o `MWh` en tablas).
  - **Suite `Rec GEFSv12` (`8` escenarios):** `{ET, IP} × {7, 14, 21, 28 días}` con pronósticos meteorológicos archivados al origen.
- **Partición desarrollo vs. OOF completo:** Los desarrollos de `Prototipos`, `SAHR` y `ASHR v1/v2` se ejecutaron únicamente sobre los **3 bloques de desarrollo `D1`, `D2`, `D3`** (`2025-11-01` a `2026-07-31`; `19` orígenes en `Rec14d`), reservando el resto de orígenes OOF históricos (`63`–`67` orígenes en `Rec`) para la evaluación confirmatoria aún no corrida.
- **Conjuntos externos independientes:** `uci_492_trafico_i94` (temporal), `openml_44145_sulfur` (tabular) y `openml_44132_cpu_act` (tabular); otros conjuntos (`44136`, `44138`, `44147`) permanecieron reservados.
- **Métrica primaria y matiz crítico:** `MAE_macro_kWh` (promedio por planta de $\mathrm{MAE}_p$ en `kWh`). **[JUSTIFICACIÓN RETROSPECTIVA]** Aunque evita que plantas con más días dominen por conteo de filas, **no elimina la dominancia por escala instalada**: un error del `1 %` en una planta de `100 MW` pesa `10x` más que en una de `10 MW`. Este error conceptual fue corregido en la auditoría editorial del manuscrito (`sm-cfhr`).

---

## 9. Validación y control de fugas

1. **Preprocesamiento estrictamente dentro de pliegues (`abe4487`):** Imputación (`nanmedian`), estandarización de predictores (`x_mean, x_scale`), centrado/escala del objetivo (`m_r, s_r`) y cribado de interacciones (`_screen_interactions`) se ajustan exclusivamente con `train` de cada fold.
2. **Separación temporal causal y embargo:** En `IP`, entrenamiento estrictamente anterior al bloque/origen (`date < first_ts` o `<= origin`); en validación interna, brecha `gap = 30d` en `D+1` y `gap >= H` en multihorizonte. En `Directo`, filtro explícito `t_end_target <= origin`.
3. **Separación espacial real en `ET`:** Exclusión completa de grupo (`grupo != unit`) tanto en el bucle externo como en la validación interna cuando hay $\ge 2$ grupos elegibles (`spatial_disjoint=True`).
4. **Congelamiento causal de anclajes en validación (`_prepare_val_metadata_v2`):** En `horizon > 1`, `anchor_mm30` y `anchor_kalman` se congelan al primer día del bloque de validación por planta para evitar que el anclaje observe días posteriores dentro de la ventana de validación.
5. **Pruebas de perturbación futura (`atol=0.0`):** Verificadas en `CF-BRH` (`3/3`), `R-ILWR-PA v3` (`3/3`) y `SM-CFHR` (`test_adaptive_structured_huber.py`): alterar `kwh`, `cap_MW` o pronósticos con `fecha > origin` produce predicciones bit a bit idénticas.

---

## 10. Optimización de hiperparámetros

- **Benchmarks oficiales, `CF-BRH` y `R-ILWR-PA v3`:** Búsqueda en rejilla fija de **4 configuraciones** por modelo sobre 3 splits internos (`12` ajustes por unidad/origen) para mantener equidad de presupuesto.
- **Selector interno `ASHR v1 / v2`:** Malla compacta contextual de **5–6 configuraciones** (evitando explosión cartesiana) ordenada por rango de complejidad con regla de parsimonia (`parsimony_tol`).
- **`SM-CFHR-HPO` (Optuna TPE en CV causal anidada):** Diseñado en `sm_cfhr/src/ashr_oof_pipeline/optimizacion_hiperparametros.py` con `B = 25` trials por fold externo (`3` splits internos = `75` fits por fold), optimizando directamente `MAE_macro_kWh` en kWh sobre `delta`, `alpha_lin` y `alpha_meteo` (cuando `weather_on=True`).
- **Asimetría de presupuesto documentada (`INFORME_PREFLIGHT_FINAL_ASHR.md`, puntos K–L):** `SM-CFHR-Fixed` ($B=0$) es la comparación principal conservadora frente a las rejillas de 4 puntos de los 22 benchmarks; `SM-CFHR-HPO` ($B=25$) requiere declararse explícitamente como comparación complementaria con mayor presupuesto de ajuste.

---

## 11. Comparación de benchmarks

- **Universo de 22 referencias (`AUDITORIA_22_BENCHMARKS.md`):** `9` modelos estándar (`scikit-learn` / `xgboost`) entrenados directamente en `kWh` + `12` adaptaciones custom sobre residuos en `kWh` + `1` línea base ingenua (`MM30`).
- **Lección metodológica sobre la «mejor referencia de biblioteca»:** Comparar contra el mínimo ex-post de las 9 bibliotecas por escenario introduce sesgo de selección si se interpreta como un único competidor preespecificado. En la auditoría correctiva de `sm-cfhr` se exigió explicitar que dicha «mejor biblioteca» varía por escenario (`Lasso` en `ET`, `BayesianRidge` en `IP`, `SVR`/`k-NN` en casos puntuales) y acompañar la comparación con pruebas múltiples (`MCS`, `DM-HLN-HAC` con Holm).
- **Frontera empírica frente a árboles:** En los 3 conjuntos externos tabulares/temporales (`cpu_act`, `sulfur`, `trafico_i94`), `SAHR`/`ASHR` con splines e interacciones mejoraron drásticamente a Huber lineal (`-17.6 %` a `-45.5 %`), pero perdieron de forma amplia y significativa frente a `Random Forest` y `HistGradientBoosting` (`+25.7 %` a `+128.8 %`).

---

## 12. Auditorías metodológicas

| Auditoría | Hallazgo o resultado clave | Archivo de respaldo |
|---|---|---|
| **Protocolo diario (`D+1`)** | Detectó y corrigió fuga de estandarización fuera de folds. | Commits `dc7bbad`, `abe4487` |
| **Fuga e inferencia `CF-BRH`** | Verificó `atol=0.0` en 3 regímenes y definió `DM-HAC-HLN` + Holm. | `scripts/evaluacion/modelo_cf_brh.py` |
| **Evaluación `R-ILWR-PA v3`** | Descubrió mediante ablación que la localidad perjudica en 4/4 escenarios y que falta equivarianza en $y$. | `INFORME_FINAL_R_ILWR_PA_V3.md` |
| **Diagnóstico de mecanismos** | Descartó pérdida asimétrica y `StudentT_ARD` EM crudo; validó Huber MAD + monotonicidad. | `INFORME_EXPERIMENTO_DIAGNOSTICO_MECANISMOS.md` |
| **Auditoría `MM30` en `Rec14d`** | Reconcilió `83,004` vs `91,134 kWh` (orígenes desplazados vs `63/67` orígenes OOF reales). | `INFORME_ARQUITECTURA_MULTIMODO_ASHR.md` |
| **Auditoría del selector `ASHR`** | Corrigió `complexity_rank` invertido y congelamiento de anclajes (`v1 -> v2`). | `INFORME_AUDITORIA_SELECTOR_ASHR.md` |
| **Auditoría de adaptatividad y parsimonia** | Demostró `0/24` mejoras significativas de `ASHR_v2` sobre `Fijo_Lineal_Mono` (`p_holm >= 0.2816`) con coste `4.8x–24x`. | `INFORME_AUDITORIA_FINAL_ADAPTATIVIDAD_Y_CONGELAMIENTO_ASHR.md` |
| **Preflight integral Pre-OOF** | `47/47` tests `PASS`, conteo exacto de fits (`19,497` Fixed / `1,481,772` HPO), `GO TÉCNICO`. | `INFORME_PREFLIGHT_FINAL_ASHR.md` |
| **Auditoría bibliográfica y 12 puntos** | Depuró `75` citas (`0` sin citar, `0` faltantes), corrigió `WCFC`/`HARC`, `MCS/SPA`, $T_{\mathrm{eff}} \ge 2H$, coercividad y correspondencia Lean 4. | `sm-cfhr` commits `b2c21a0`, `316f223` |

---

## 13. Parsimonia y selección

El punto de inflexión metodológico de toda la investigación ocurrió en `INFORME_AUDITORIA_FINAL_ADAPTATIVIDAD_Y_CONGELAMIENTO_ASHR.md`:
- Al evaluar `ASHR_v1_Original`, `ASHR_v2_Horizonte` y `ASHR_v2_Estabilidad` frente a la configuración fija `Fijo_Lineal_Mono` (Opción C) en los 8 escenarios `D1`–`D3`, **ninguna de las 24 comparaciones pareadas alcanzó significancia tras Holm (`p_holm >= 0.2816`)**.
- La ganancia del selector en `D+1 IP + clima` se concentraba en una sola planta/grupo (**Grupo 7**, `-12,731.7 kWh`), mientras que en `D+1 IP sin clima` empeoraba a 11/17 plantas y en `Rec14d IP` degradaba frente a `Fijo_Lineal_Mono` (`83,772` vs `83,272 kWh` sin clima; `78,757` vs `77,702 kWh` con `GEFSv12`).
- **[DECISIÓN HISTÓRICA]** Se congeló `Fijo_Lineal_Mono` (`SM-CFHR`) como modelo principal (`7/8` victorias exploratorias frente a la mejor biblioteca, `0.21–8.96 s` por escenario frente a `3.73–44.51 s` de `ASHR_v2`), relegando el selector adaptativo a ablación documentada.

---

## 14. Robustez

- **Pruebas de estrés diseñadas (`diagnostico_mecanismos`, `desarrollo_competitivo`):**
  1. `submuestra_50pct`: reducción al 50 % de los datos de entrenamiento.
  2. `atipicos_10pct`: corrupción del 10 % de etiquetas en entrenamiento.
  3. `colinealidad`: inyección de colinealidad en predictores.
- **Comportamiento observado:**
  - `StudentT_ARD` y `StudentT_NoARD` colapsaron hasta **`-33.91 %`** bajo `atipicos_10pct` porque la reestimación conjunta de la precisión de ruido $\tau$ en EM absorbe atípicos agrupados y desestabiliza los pesos.
  - `C_Huber_Spline` sin regularización diferenciada colapsó en `D+1 IP + clima` bajo `submuestra_50pct` (`-27.94 %`) y `colinealidad` (`-23.06 %`).
  - `Mono_Huber_Sym` (precursor directo de `SM-CFHR`) mantuvo **100 % de convergencia** y desempeño positivo o neutro en todos los escenarios de estrés.
- **Matiz teórico sobre punto de ruptura (corregido en `sm-cfhr`):** La escala fija por `MAD` ($1.4826\,\mathrm{MAD}$) es robusta hasta el `50 %` de contaminación **solo mientras `MAD > 0`**; si más del `50 %` de los residuos coinciden en un valor constante (`MAD = 0`), la implementación recurre a la desviación estándar (`np.std`), cayendo el punto de ruptura a `0`.

---

## 15. Inferencia estadística

- **Pruebas utilizadas:**
  - **Diebold–Mariano con corrección de Harvey–Leybourne–Newbold y varianza HAC (`DM-HLN-HAC`):** sobre errores diarios promedio de flota (justificado por autocorrelación Ljung–Box $p < 0.001$ y no normalidad Shapiro–Wilk $p < 0.003$).
  - **Bootstrap estacionario de Politis–Romano:** para intervalos de confianza al 95 % sin supuestos paramétricos.
  - **Model Confidence Set (`MCS`, Hansen–Lunde–Nason) y `SPA`:** para identificar el conjunto de modelos no significativamente inferiores.
  - **Corrección de Holm–Bonferroni:** control de tasa de error por familia en comparaciones múltiples.
- **Limitaciones y advertencias verificadas:**
  1. **Degeneración de `HLN` con $T_{\mathrm{eff}} < 2H$:** en `Rec14d` sobre `D1`–`D3` ($T_{\mathrm{eff}} \le 19 < 28$), el factor HLN degenera (`p_dm_hln ~ 0.9999`), por lo que no puede concluirse igualdad real sin aumentar orígenes (OOF completo).
  2. **Sobrerrechazo de Giacomini–White (`GW`) con `L=0`:** en simulaciones `AR(1)` bajo $H_0$, `GW` con `tau=1` alcanzó tasa de rechazo `0.2083` (`INFORME_PREFLIGHT_FINAL_ASHR.md`, punto M), por lo que no debe usarse como prueba única.
  3. **Calibración con solo 120 simulaciones:** advertido en la auditoría correctiva de `sm-cfhr` (insuficiente para estimar tasas de cola con precisión fina).
  4. **Interpretación correcta de `MCS`/`SPA`:** la permanencia en el MCS indica **ausencia de evidencia para descartar el modelo**, no demostración de superioridad estricta.

---

## 16. Congelamiento científico

- **Disciplina de versionado:** Ninguna evaluación confirmatoria debe lanzarse sin código congelado con **commit + tag Git** y verificación de hashes **SHA-256** antes de iniciar.
- **Tags verificados:** `rilwr-pa-v3-protocol` (`cae2e98`), `sm-cfhr-oof-v1.0` (`d71bba1`), `sm-cfhr-oof-v1.1` (`73634ce`), `v1.0.3-polyform` (`afe70a0`/`316f223`).
- **Manifiesto congelado (`InvML/experiments/config_ashr_congelada.json`):** Fija hiperparámetros (`n_knots=0, structured=True, alpha_lin=0.01, alpha_meteo=0.1, use_mono=True, anchor="none", delta=1.35, max_iter=400, tol=1e-7, random_state=2026`), lista exacta de variables, entorno software (`Python 3.11.15`, `NumPy 2.3.5`, `SciPy 1.16.3`, `pandas 2.3.3`) y `autorizacion_alcance_solar_docente: false`.
- **Verificación formal adicional (`sm-cfhr`):** `26` teoremas formalizados en Lean 4 (`v4.36.0`, Mathlib `fc4f59e5...`, `0 sorry`) sobre convexidad, diferenciabilidad, Lipschitz del gradiente, monotonicidad y propiedades del objetivo, manteniendo correspondencia explícita con el código sin alterar afirmaciones matemáticas para encajar artificialmente.

---

## 17. Gestión de recursos

| Experimento / Pipeline | Cómputo medido / estimado | Memoria / Almacenamiento | Mecanismos de eficiencia |
|---|---|---|---|
| `R-ILWR-PA v3` (28 esc. + 3 ext.) | `1,118.3 s` (12 núcleos) + `871.08 s` | — | Precomputación de productos $\Phi_i, \Psi_i$, resolución por lotes BLAS (`batch_size=200`). |
| Diagnóstico mecanismos | `1,211.76 s` | — | Presupuesto acotado (4 configs), `L-BFGS-B` analítico. |
| Desarrollo competitivo (`SAHR`) | `2,361.61 s` | — | Cribado de interacciones en 2 etapas tras ajuste lineal+spline. |
| Arquitectura multimodo + selector `v2` + adaptatividad | `1,540.51 s` + `1,008.89 s` + `459.25 s` | — | Malla compacta contextual (5–6 configs en lugar de producto cartesiano). |
| **OOF definitivo `SM-CFHR-Fixed` (estimado preflight)** | **`19,497` fits (~14.3 min)** | Pico `5.18 MB` RAM (`tracemalloc`) | Escritura atómica (`*.tmp` + `os.replace`) y checkpointing granular por unidad/origen (`checkpoint_parcial.json`). |
| **OOF definitivo `SM-CFHR-HPO (B=25)` (estimado preflight)** | **`487,425` trials / `1,481,772` fits (~9.9 h)** | `~2.5 MB`/trial; `<120 MB` disco total | Misma arquitectura atómica + reanudación segura tras interrupciones. |

---

## 18. Errores identificados y corregidos

| Error identificado | Cómo se detectó | Corrección aplicada |
|---|---|---|
| **Fuga de estandarización fuera de folds (`D+1`)** | Auditoría de protocolo diario (`dc7bbad`). | Mover `StandardScaler` y estadísticas dentro de cada fold (`abe4487`). |
| **Discrepancia `MM30` en `Rec14d` (`83,004` vs `91,134 kWh`)** | Comparación cruzada en `arquitectura_multimodo`. | Alinear por claves exactas `(code, origen, lead_dias)` de `predicciones_oof.csv`; documentar `19` orígenes `D1`–`D3` vs `63/67` OOF. |
| **Falta de equivarianza de escala en `R-ILWR-PA v3`** | Colapso en `uci_492_trafico_i94` (`MAE = 1,633.2` vs `375.6` de Huber). | En `prototipos_mecanismos` y `SAHR`/`SM-CFHR` se normaliza $y$ por $(y - m_y)/\hat{\sigma}_y$ **antes** de aplicar penalizaciones $L_2$. |
| **`complexity_rank` invertido + anclaje no congelado en `ASHR v1`** | Diagnóstico de `310` particiones `Rec14d IP`. | Reordenar `mh_lin_struct_mono` a `rank=1` y congelar `anchor_mm30`/`kalman` al primer día del bloque en `_prepare_val_metadata_v2`. |
| **Atribución bibliográfica errónea (`WCFC`, `HARC`, `MARB`)** | Auditoría de código en `produccion_multihorizonte.py`. | Eliminar citas ficticias (`nikodinoska2022elastic`, `bates2015lme4`), aclarar que `MARB` tiene `monotone_constraints=0` en el benchmark. |
| **Afirmaciones estadísticas/editoriales imprecisas (`sm-cfhr`)** | Auditoría correctiva de 12 puntos sobre el manuscrito. | Corregir interpretación de `MCS/SPA` en H2, dominancia de escala en `MAE_macro_kWh`, punto de ruptura cuando `MAD=0`, recuento de `5` ablaciones + completo, y prueba de coercividad. |

---

## 19. Prácticas que resultaron útiles

1. **Normalización física adimensional del objetivo** antes de regularizar o transferir entre unidades heterogéneas.
2. **Ablaciones sistemáticas de sustracción** (quitar localidad, quitar Huber, quitar parsimonia) para descubrir qué componente aporta realmente la ganancia.
3. **Pruebas unitarias de propiedades matemáticas + fuga (`atol=0.0`)** antes de lanzar experimentos costosos.
4. **Auditoría explícita de parsimonia vs. complejidad** antes de congelar: evitó publicar un selector `4.8x–24x` más lento sin mejora significativa.
5. **Etiquetado estricto de evidencia (`EXPLORATORIO_DESARROLLO` vs. confirmatorio)** y documentación honesta de fracasos.
6. **Checkpointing granular y escritura atómica** para corridas largas multi-hora.

---

## 20. Prácticas que no resultaron útiles

1. **Complejidad local gaussiana (`h <= 3`) en alta dimensión y muestras cortas** ($p=17, n \approx 500$): la varianza local destruye la ganancia de sesgo.
2. **Pérdida asimétrica en rollouts recursivos multi-paso:** introduce deriva acumulativa severa de sesgo (`MBE = -21,649 kWh`).
3. **Reestimación conjunta EM de escala de ruido bajo atípicos (`StudentT_ARD`):** colapsa hasta `-33.91 %` con `10 %` de corrupción.
4. **Proliferación de 12+ variantes residuales ad-hoc** sin haber resuelto primero la representación física del objetivo (`kWh` vs `CF`).
5. **Confiar en métricas agregadas** sin desglose por grupo/planta (ocultaba el efecto extremo del Grupo 7).
6. **Usar `GW` con `L=0` o `HLN` con $T_{\mathrm{eff}} < 2H$** sin verificar calibración bajo autocorrelación.

---

## 21. Metodología generalizable (9 fases)

1. **Fase 1 — Formulación física y adimensionalización:** Identificar invariantes de escala del dominio y normalizar el objetivo respecto a una capacidad/tamaño operativo causal.
2. **Fase 2 — Línea base causal y protocolo anti-fuga:** Definir referencia ingenua estrictamente causal, particiones con embargo temporal y separación espacial/entidad, y pruebas unitarias de perturbación futura (`atol=0.0`).
3. **Fase 3 — Banco de benchmarks equitativo:** Comparar contra bibliotecas estándar y modelos simples bajo idéntico presupuesto y exactamente las mismas claves de observación.
4. **Fase 4 — Diagnóstico de mecanismos aislados:** Probar mecanismos individuales (pérdida robusta, monotonicidad, filtros de estado, regularización estructurada) en implementaciones limpias antes de combinarlos.
5. **Fase 5 — Verificación matemática y unitaria:** Validar gradientes analíticos, condiciones KKT, equivarianza de traslación/escala y casos límite.
6. **Fase 6 — Pruebas de estrés y sensibilidad:** Evaluar submuestreo (`50 %`), atípicos (`10 %`) y colinealidad antes de promover un estimador.
7. **Fase 7 — Auditoría de parsimonia y ablación:** Contrastar cualquier selector adaptativo o extensión no lineal frente a su versión fija más simple con inferencia pareada y análisis de coste.
8. **Fase 8 — Inferencia dependiente con corrección múltiple:** Usar varianzas `HAC`, bootstrap estacionario, `MCS` y corrección `Holm`, verificando $T_{\mathrm{eff}} \ge 2H$ y calibración.
9. **Fase 9 — Congelamiento versionado y evaluación confirmatoria separada:** Fijar commit/tag/SHA-256 y preflight `GO/NO-GO` antes de tocar conjuntos reservados u OOF definitivo.

---

## 22. Transferencia a SOBUSA

### Análisis por subsistema de SOBUSA

1. **Predicción de demanda:**
   - **Qué transferir:** Normalización adimensional de demanda respecto a capacidad/oferta de ruta o histórico móvil causal; pérdida simétrica de Huber con escala MAD fija (para protegerse de días atípicos/festivos/eventos sin colapsar); regularización $L_2$ diferenciada entre memoria reciente de demanda y variables exógenas (clima/calendario/eventos); restricciones monótonas donde exista causalidad física/operativa clara.
   - **Precaución:** Si la demanda presenta interacciones no lineales fuertes (hora $\times$ día $\times$ zona), las lecciones de `cpu_act`/`trafico_i94` demuestran que un regresor aditivo lineal/spline no igualará a ensambles de árboles (`HistGradientBoosting` / `Random Forest`); debe incluirse comparación directa contra árboles desde la Fase 3.
2. **Simulación discreta de transporte:**
   - **Qué transferir:** Pruebas de **perturbación futura `atol=0.0`** para garantizar que el simulador y los modelos acoplados no lean estados futuros; congelamiento de variables de estado al inicio de cada ventana de despacho (`_prepare_val_metadata_v2`); monitoreo explícito de **deriva de sesgo (`MBE`) en rollouts multi-paso** (lección de `Mono_Huber_Asym` y atenuación geométrica `lead_damp`).
   - **Precaución:** Evitar acoplar pérdidas asimétricas dentro de la predicción puntual que alimenta un simulador recursivo; cualquier asimetría de costos operativos pertenece a la **política de despacho**, no al estimador puntual de demanda.
3. **Evaluación de políticas de despacho:**
   - **Qué transferir:** Separación estricta entre escenarios de desarrollo y evaluación confirmatoria; uso de **alineación exacta por clave `(entidad, origen, horizonte)`**; inferencia pareada dependiente (`DM-HLN-HAC` verificando $T_{\mathrm{eff}} \ge 2H$, bootstrap estacionario y `MCS` con Holm); **auditoría de parsimonia** (no adoptar políticas adaptativas complejas si no superan estadísticamente a una política fija interpretable).

### Matriz de transferibilidad a SOBUSA

| Práctica / Componente | Nivel de transferibilidad | Adaptación requerida en SOBUSA | Riesgo principal si se traslada mal |
|---|---|---|---|
| **Normalización adimensional (`CF`)** | **Alta** | Normalizar demanda por capacidad vehicular/frecuencia o base histórica causal por ruta. | Dominancia de rutas troncales de alto volumen en MAE agregado. |
| **Huber MAD + $L_2$ estructurada + monotonicidad** | **Alta** | Definir grupos de covariables (memoria vs exógenas) y signos monótonos validados por dominio. | Pérdida de precisión frente a árboles si dominan no linealidades fuertes. |
| **Pruebas de fuga (`atol=0.0`) y congelamiento de origen** | **Alta** | Adaptar perturbación futura a eventos de despacho, demanda y tiempos de viaje. | Fuga sutil en variables de estado del simulador. |
| **Auditoría de parsimonia antes de congelar** | **Alta** | Contrastar políticas/selectores complejos vs regla fija con `p_holm` y coste computacional. | Sobreingeniería operativa sin ganancia real. |
| **Inferencia `HAC` + bootstrap estacionario + `MCS`** | **Alta** | Verificar $T_{\mathrm{eff}} \ge 2H$ en horizontes de evaluación y corregir por multiplicidad. | Falsos positivos por autocorrelación o muestras cortas. |
| **Pruebas de estrés (`atipicos_10pct`, `submuestra_50pct`)** | **Alta** | Simular caídas de sensores/conteo y picos atípicos de demanda. | Colapso silencioso ante días atípicos extremos. |
| **Checkpointing granular + escritura atómica** | **Alta** | Aplicar a simulaciones discretas y barridos de políticas de largo cómputo. | Pérdida de resultados parciales o corrupción de archivos. |
| **Filtros causales (`causal_kalman_cf`)** | **Media** | Usar solo como generador de señal/ancla de nivel, nunca como único predictor. | Sesgo en cambios bruscos de régimen si $q/r$ no se ajusta. |
| **Splines cuantiles + interacciones (`SAHR`)** | **Media** | Útil solo cuando se requiera interpretabilidad aditiva suave con suficiente muestra. | Sobreajuste en rutas con poca historia; inferior a GBM en tabulares complejos. |
| **Selector multimodo (`ASHR v1/v2`)** | **Baja** | Evitar en producción salvo que una ablación demuestre ganancia significativa por régimen. | Coste `5x–24x` mayor y varianza de selección. |

---

## 23. Limitaciones

1. **Evaluación OOF definitiva no ejecutada:** Toda la evidencia de `SM-CFHR` (`Fijo_Lineal_Mono`) en `InvML` es exploratoria (`D1`–`D3`); no existen aún métricas OOF definitivas sobre los `28` escenarios completos.
2. **Sesgo de selección acumulada sobre el mismo panel solar:** Las generaciones `K1/W1` $\rightarrow$ `CF-BRH` $\rightarrow$ `R-ILWR-PA` $\rightarrow$ `SAHR` $\rightarrow$ `ASHR` $\rightarrow$ `SM-CFHR` fueron diseñadas y depuradas observando iterativamente los bloques `D1`–`D3` de las mismas `17` plantas (`2024–2026`).
3. **Brecha frente a ensambles de árboles en no linealidades tabulares:** Verificada en `cpu_act`, `sulfur` y `trafico_i94`.
4. **Incompletitud de verificación operativa menor:** Arranque en vivo del dashboard Dash (`dash` ausente en `solarpv-eda`), actualización del Jupyter Book con resultados OOF de `SM-CFHR`, y ausencia en el repositorio de las transcripciones privadas JSONL citadas en `02_CRONOLOGIA.md`.

---

## 24. Conclusiones

La investigación `InvML` $\rightarrow$ `SM-CFHR` construyó un flujo científico maduro de auditoría, control de fugas, ablación y congelamiento que compensó con creces los errores iniciales de formulación. Para **SOBUSA**, el activo más valioso no es un modelo único, sino **el protocolo de 9 fases**: adimensionalizar el problema, blindar la causalidad con pruebas `atol=0.0`, aislar mecanismos mediante ablaciones, exigir pruebas de estrés antes de aceptar complejidad, y someter cualquier selector o política adaptativa a una auditoría de parsimonia antes del congelamiento confirmatorio.
