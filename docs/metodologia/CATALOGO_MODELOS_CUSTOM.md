# Catálogo Exhaustivo de Modelos y Algoritmos Personalizados (`InvML` / `SM-CFHR`)

> **Propósito:** Inventariar, reconciliar y evaluar todos los modelos y variantes algorítmicas personalizados desarrollados, evaluados o descartados durante la investigación de pronóstico fotovoltaico (`InvML` $\rightarrow$ `SM-CFHR`), preservando su formulación, procedencia empírica, limitaciones y potencial de transferencia al proyecto **SOBUSA**.  
> **Naturaleza del documento:** Auditoría retrospectiva de solo lectura. **No** ejecuta entrenamientos ni modifica código o resultados históricos.

---

## 1. Resumen del inventario

- **Total de algoritmos/variantes personalizados catalogados:** `25` algoritmos/variantes propios organizados en **`6` familias algorítmicas** (`F1`–`F6`), más **`3` prototipos de transferencia externa** en notebooks *legacy* (`TWE`, `ARPR`, `EWT-M5`) cuya implementación completa no fue promovida a `src/` ni auditada línea a línea, y **`10` referencias externas** (`9` modelos estándar de `scikit-learn`/`xgboost` + la línea base ingenua `MM30`).
- **Reconciliación de identidad:** Se unificaron los alias documentados entre notebooks iniciales, scripts de benchmark y clases de `src/` únicamente cuando existe respaldo directo en código o documentación (`K1 = RLAC`, `W1 = IWLAR`, `R1 = PDEC`, `N1 = ELAC`, `N2 = KLAC`, `Q1 = RARC`, `B1 = MARB`, `Q2 = RQRF`, `F1 = WCFC`, `M1 = SRMOS`, `H1 = HARC`, `G1 = ABGPR`, y `Fijo_Lineal_Mono = ASHR-Fixed = SM-CFHR`).
- **Estado de la configuración final:** `SM-CFHR` (`Fijo_Lineal_Mono` / `AdaptiveStructuredHuberRegressor` con `selection="fixed"`, envuelto en `SMCFHRRegressor`) está congelado en `v1.1` / `v1.0.3-polyform`, pero **su evaluación OOF definitiva sobre los 28 escenarios aún no se ha ejecutado**.

---

## 2. Criterios de clasificación

Cada modelo del catálogo se clasifica según cinco ejes verificables:
1. **Familia algorítmica (`F1`–`F6`):** Agrupación por espacio de representación, función de pérdida y mecanismo de adaptación.
2. **Implementación (`R2`):** *Propia pura* (100 % NumPy/SciPy sin regresores ni escaladores de `sklearn`/`xgboost`) vs. *Wrapper* (delegación en `sklearn`/`xgboost`).
3. **Estatus de evidencia:**
   - *Benchmark 28 escenarios:* evaluado bajo protocolo común en los 28 escenarios solares.
   - *Exploratorio (`D1`–`D3`):* evaluado solo en bloques de desarrollo (`2025-11-01` a `2026-07-31`).
   - *Independiente externo:* evaluado en `uci_492_trafico_i94`, `openml_44145_sulfur`, `openml_44132_cpu_act`.
   - *No ejecutado (confirmatorio):* pipeline congelado, OOF definitivo pendiente.
4. **Estado en la investigación:** `Seleccionado (congelado)`, `Ablación documentada`, `Superado / Histórico`, `Descartado`, `No verificable completamente`.
5. **Nivel de comprobación:** **Verificado directamente** (código + resultados en disco), **Respaldado documentalmente**, **Inferido**, **No verificable**.

---

## 3. Tabla maestra de modelos

| ID Canónico | Alias históricos | Familia | Fuente principal | Implementación | Estado final | Evidencia disponible |
|---|---|---|---|---|---|---|
| `RLAC` | `K1`, `ModeloAnomalias` | `F1` | `src/original_model.py`, `produccion_multihorizonte.py` | Wrapper `sklearn` (`Ridge`) | Histórico | Benchmark 28 esc. |
| `IWLAR` | `W1`, `RegresionLocal` | `F1` | `src/original_model.py`, `iwlar_produccion.py` | Propia NumPy/SciPy (W1) / `Ridge` (MH) | Histórico | Benchmark 28 esc. |
| `WCFC` | `F1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/07_f1...` | Wrapper `sklearn` (`Ridge`+`HuberRegressor`) | Histórico (líder `D+1 IP+clima`) | Benchmark 28 esc. |
| `ABGPR` | `G1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/10_g1...` | Wrapper `sklearn` (`GPR`) | Descartado (escala $O(n^3)$) | Benchmark 28 esc. |
| `HARC` | `H1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/09_h1...` | Sistema lineal cerrado NumPy | Histórico | Benchmark 28 esc. |
| `SRMOS` | `M1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/08_m1...` | Wrapper `sklearn` (`Ridge`) | Histórico | Benchmark 28 esc. |
| `ELAC` | `N1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/02_n1...` | Wrapper `sklearn` (`Ridge`) | Histórico (líder `D+1 IP sin clima`) | Benchmark 28 esc. |
| `KLAC` | `N2` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/03_n2...` | Kalman 1D + `Ridge` | Histórico (líder `D+1 ET sin clima`) | Benchmark 28 esc. |
| `RARC` | `Q1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/04_q1...` | Wrapper `sklearn` (`HuberRegressor`) | Histórico | Benchmark 28 esc. |
| `RQRF` | `Q2` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/06_q2...` | Wrapper `sklearn` (`RandomForest`) | Histórico (líder `D+1 ET+clima` prev.) | Benchmark 28 esc. |
| `PDEC` | `R1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/01_r1...` | Wrapper `sklearn` (`Ridge`) | Histórico | Benchmark 28 esc. |
| `MARB` | `B1` | `F1` | `produccion_multihorizonte.py`, `modelos_d1/05_b1...` | Wrapper `xgboost` (`XGBRegressor`) | Histórico | Benchmark 28 esc. |
| `CRNM` | — | `F2` | `notebooks/legacy/actuales/24_crnm_prototipo.ipynb` | Notebook legacy | Descartado | `resultados/crnm_prototipo/` |
| `TWE` / `ARPR` / `EWT-M5` | — | `F2` | `notebooks/legacy/actuales/25..27` | Notebooks legacy | No verificable | Sin resultados en benchmark solar |
| `CF-BRH` | — | `F3` | `scripts/evaluacion/modelo_cf_brh.py` | Wrapper `sklearn` (`BayesianRidge`+`Huber`) | Superado por `SM-CFHR` (`R2`) | Benchmark 28 esc. |
| `R-ILWR-PA v3` | `RobustPriorAnchoredLocalRegressor` | `F4` | `src/rilwr_pa.py` | **Propia NumPy/SciPy** | Descartado (`R3` no cumplido) | 28 esc. + ablación + 3 ext. |
| `GlobalHuberEquivariant` | `Ref_Huber_Global`, `A_Huber_Global` | `F5` | `src/prototipos_mecanismos.py` | **Propia NumPy/SciPy** (`L-BFGS-B`) | Base diagnóstica | Exploratorio `D1`–`D3` + 3 ext. |
| `StudentTARDRegressor` | `StudentT_ARD`, `StudentT_NoARD` | `F5` | `src/prototipos_mecanismos.py` | **Propia NumPy/SciPy** (EM) | Descartado (colapso atípicos / no conv.) | Exploratorio `D1`–`D3` |
| `AsymmetricMonotoneHuberRegressor` | `Mono_Huber_Sym`, `Mono_Huber_Asym` | `F5` | `src/prototipos_mecanismos.py` | **Propia NumPy/SciPy** (FISTA) | `Asym` descartado; `Sym` promovido | Exploratorio `D1`–`D3` |
| `causal_ewma_cf` / `causal_kalman_cf` | `Nivel_EWMA`, `Nivel_Kalman_Conv`, `Nivel_Kalman_Rob` | `F5` | `src/prototipos_mecanismos.py` | **Propia NumPy** | Descartado como predictor único; útil como filtro | Exploratorio `D1`–`D3` |
| `StructuredAdditiveHuberRegressor` | `SAHR`, Prototipos `C`, `D`, `E`, `F` | `F6` | `src/modelo_aditivo_huber.py` | **Propia NumPy/SciPy** (`L-BFGS-B`) | Intermedio hacia `ASHR` | Exploratorio `D1`–`D3` + 3 ext. |
| `AdaptiveStructuredHuberRegressor` (`v1`, `v2`) | `ASHR_v1`, `ASHR_v2_Estabilidad`, `ASHR_v2_Horizonte` | `F6` | `src/adaptive_structured_huber.py` | **Propia NumPy/SciPy** (`L-BFGS-B`) | Ablación adaptativa documentada | Exploratorio `D1`–`D3` + 3 ext. |
| **`SM-CFHR` (`Fijo_Lineal_Mono`)** | `ASHR-Fixed`, `SMCFHRRegressor`, `SM-CFHR-HPO` | `F6` | `src/adaptive_structured_huber.py`, `sm_cfhr/estimator.py` | **Propia NumPy/SciPy** (`L-BFGS-B`) | **Seleccionado (congelado)** | Exploratorio `D1`–`D3` (**OOF pendiente**) |

---

## 4. Familias algorítmicas

- **F1 — Modelos residuales en $\text{kWh}$ sobre nivel reciente (`12` modelos):** Modelan $r_{\mathrm{std}} = ((y - \text{nivel}) - \bar{r})/s_r$ en `kWh` usando `sklearn`/`xgboost`, reconstruyendo $\hat{y} = \text{nivel} + \bar{r} + s_r \hat{r}_{\mathrm{std}}$. Útiles en intraplanta, limitados en transferencia espaciotemporal por no normalizar por capacidad instalada.
- **F2 — Prototipos experimentales y transferencia *legacy* (`CRNM`, `TWE`, `ARPR`, `EWT-M5`):** Exploraciones tempranas en notebooks `24`–`27`.
- **F3 — Ensamble híbrido Bayesiano–Huber en espacio de Factor de Capacidad (`CF-BRH`):** Primer modelo que unifica normalización física $CF = y / (24{,}000 \cdot \mathrm{cap})$, contracción causal $\lambda$ y atenuación geométrica `0.85**(lead-1)` en rollouts.
- **F4 — Regresión local robusta anclada a prior global (`R-ILWR-PA v3`):** Implementación pura NumPy/SciPy mediante MM-IRLS de Huber local ponderado por kernel gaussiano y anclaje cuadrático al prior global.
- **F5 — Prototipos diagnósticos de mecanismos puros y filtros causales (`5` estimadores/filtros):** Diseñados para aislar cada mecanismo matemático (equivarianza MAD, Student-t EM/ARD, FISTA monótono simétrico/asimétrico, filtros causales 1D EWMA/Kalman).
- **F6 — Regresión aditiva y multimodo estructurada robusta (`SAHR`, `ASHR v1/v2`, `SM-CFHR`):** Unifica pérdida Huber equivariante MAD, regularización $L_2$ diferenciada por familias, restricciones de caja monótonas $\theta_j \ge 0$, splines cuantiles opcionales y selector interno con parsimonia, convergiendo en la configuración fija congelada `SM-CFHR`.

---

## 5. Ficha técnica de cada modelo

### Familia F1 — Los 12 modelos residuales del benchmark

1. **`RLAC` (`K1` / `ModeloAnomalias`):**
   - *Código:* `InvML/src/original_model.py`, `produccion_multihorizonte.py`.
   - *Problema y formulación:* Corrige la media móvil de 30 días ($\bar{y}_{30}$) mediante `Ridge(alpha)` sobre anomalías meteorológicas estandarizadas: $\hat{y} = L_{p,D} + \hat{\beta}_0 + \hat{\beta}^\top z$.
   - *Evidencia:* `D+1 ET+clima = 79,444.5`, `IP+clima = 57,768.1 kWh`. *Limitación:* opera en `kWh` brutos.
2. **`IWLAR` (`W1` / `RegresionLocal`):**
   - *Código:* `InvML/src/original_model.py`, `scripts/evaluacion/iwlar_produccion.py`.
   - *Problema y formulación:* Regresión localmente ponderada tipo LOESS/LWL sobre el residuo de nivel con kernel gaussiano en anomalías y pesos jerárquicos $c_i(q) \in \{1, \rho_g, \rho_o\}$ más penalización $\gamma S(q)\|\theta\|_2^2$.
   - *Evidencia:* `D+1 ET+clima = 78,866.5`, `IP+clima = 58,050.1`, `IP sin clima = 87,503.3`. *Limitación:* método perezoso $O(m n k^2)$ y sensible a escala en `kWh`.
3. **`WCFC` (`F1`):**
   - *Código:* `produccion_multihorizonte.py`.
   - *Formulación:* Combinación convexa fija $(1-w)\hat{y}_{\mathrm{Ridge}} + w\hat{y}_{\mathrm{Huber}}$ sobre residuo en `kWh` (no usa Elastic Net).
   - *Evidencia:* **Mejor modelo previo en `D+1 IP + clima` (`57,457.5 kWh`)**. Inspiró la combinación de `CF-BRH`.
4. **`ABGPR` (`G1`):**
   - *Formulación:* `GaussianProcessRegressor` con núcleo `Constant*RBF + WhiteKernel(0.2)` (`optimizer=None`) sobre submuestra reciente estratificada.
   - *Evidencia:* Peor rendimiento en `D+1 ET+clima` (`91,275.8 kWh`); escalabilidad $O(n^3)$.
5. **`HARC` (`H1`):**
   - *Formulación:* Sistema lineal cerrado $(A^\top A + \mathrm{diag}(\mathrm{penalty}))\beta = A^\top r_{\mathrm{std}}$ con efectos penalizados por planta/grupo e interacción con radiación (no usa `lme4`/REML).
   - *Evidencia:* Segundo mejor custom en `D+1 ET+clima` (`76,115.5 kWh`).
6. **`SRMOS` (`M1`):**
   - *Formulación:* `Ridge(alpha=1)` sobre columna nula en ventana reciente de $w$ días (corrección de sesgo constante reciente).
   - *Evidencia:* Débil sin clima (`84,709`–`85,563 kWh`).
7. **`ELAC` (`N1`):**
   - *Formulación:* `Ridge(alpha=1)` sobre residuo respecto a nivel EWMA causal (`ewma_alpha`).
   - *Evidencia:* **Mejor custom previo en `D+1 IP sin clima` (`77,730.8 kWh`)**.
8. **`KLAC` (`N2`):**
   - *Formulación:* Filtro de Kalman 1D escalar (`kalman_q`) para el nivel + `Ridge(alpha=1)` sobre el residuo.
   - *Evidencia:* **Mejor custom previo en `D+1 ET sin clima` (`77,986.1 kWh`)**. Su normalización interna del nivel inspiró llevar el espacio $CF$ a todo `CF-BRH`.
9. **`RARC` (`Q1`):**
   - *Formulación:* `HuberRegressor(epsilon)` sobre residuo estandarizado en `kWh`.
   - *Evidencia:* Muy competitivo en multihorizonte `GEFSv12 ET` (`84,602.2` en 14d; `87,754.6` en 21d; `89,760.7` en 28d). Control directo para aislar el paso de `kWh` a `SM-CFHR` en `CF`.
10. **`RQRF` (`Q2`):**
    - *Formulación:* `RandomForestRegressor` + distribución empírica de residuos en hojas (`leaf_res`) para estimar mediana condicional.
    - *Evidencia:* **Mejor custom previo en `D+1 ET + clima` (`76,008.8 kWh`)**.
11. **`PDEC` (`R1`):**
    - *Formulación:* `Ridge(alpha)` sobre residuo añadiendo `deviation_D` (retorno a la media 1d/7d/30d).
    - *Evidencia:* Competitivo en `D+1 IP+clima` (`57,665.0`), pero amplifica ruido en horizontes 21–28d al carecer de atenuación geométrica.
12. **`MARB` (`B1`):**
    - *Formulación:* `XGBRegressor` (`reg:squarederror`) sobre residuo; en `produccion_multihorizonte.py` las restricciones monótonas aparecen desactivadas (`monotone_constraints=0`).
    - *Evidencia:* `D+1 ET+clima = 78,793.3`, `IP+clima = 58,843.9 kWh`.

### Familia F2 — Prototipos *legacy* (`CRNM`, `TWE`, `ARPR`, `EWT-M5`)

13. **`CRNM`:**
    - *Código y resultados:* `notebooks/legacy/actuales/24_crnm_prototipo.ipynb`, `resultados/crnm_prototipo/resumen_desarrollo.csv`.
    - *Evidencia:* En `4,303` filas (`17` plantas) obtuvo `MAE_macro = 0.03492` (en unidades normalizadas), ligeramente peor que `K1` (`0.03466`) y mejor que `Random Forest` (`0.03631`). No fue promovido a `src/` ni al benchmark de 28 escenarios.
14. **`TWE` / `ARPR` / `EWT-M5`:** Notebooks `25`, `26`, `27` de transferencia (carga, eólica, gas); ver Sección 10.

### Familia F3 — `CF-BRH`

15. **`CF-BRH` (*Capacity-Factor Bayesian-Huber Residual*):**
    - *Código:* `InvML/scripts/evaluacion/modelo_cf_brh.py`.
    - *Formulación:* Normaliza $CF = y / (24{,}000 \cdot \mathrm{cap\_MW\_D})$, modela $r_{CF} = CF_y - CF_{30}$ con mezcla fija `0.5 * BayesianRidge + 0.5 * HuberRegressor(epsilon=1.35, alpha=1.0)`, contracción causal $\lambda \in \{0.20, 0.50, 0.80, 1.00\}$ elegida en CV interna, atenuación `0.85**(lead-1)` sobre $(CF_7 - CF_{30})$ y $(CF_1 - CF_7)$, y recorte físico $CF \in [0, 1]$.
    - *Evidencia:* Evaluado en los **28 escenarios** (`resumen_cf_brh_28_escenarios.csv`): `1/23` en `D+1 ET+clima` (`60,299.5 kWh`, `-21.5 %` vs `Lasso`, $p_{\mathrm{DM\text{-}Holm}} = 8.40 \times 10^{-27}$), `1/23` en `Rec ET+GEFSv12` 14d/21d/28d, `1/23` en `Rec sin clima` 14d–28d; pierde en `D+1 IP+clima` (`62,085.1`, `14/23` vs `WCFC = 57,457.5`).
    - *Limitación:* Delegaba el ajuste en `sklearn` (no cumplía requisito `R2` de implementación propia pura).

### Familia F4 — `R-ILWR-PA v3`

16. **`R-ILWR-PA v3` (`RobustPriorAnchoredLocalRegressor`):**
    - *Código:* `InvML/src/rilwr_pa.py` (`100 %` NumPy/SciPy, compatible `BaseEstimator`/`RegressorMixin`).
    - *Formulación:* Fase 1 minimiza objetivo global Huber + $L_2$ ($\tau, \tau_0$) mediante MM-IRLS con Cholesky; Fase 2 resuelve por lotes BLAS la M-estimación local de Huber ponderada por kernel gaussiano (ancho $h$) y factores jerárquicos $(\rho_g, \rho_o)$ con anclaje cuadrático $\frac{\gamma}{2}\|\theta - \theta_{\mathrm{glob}}\|_2^2$.
    - *Evidencia (`INFORME_FINAL_R_ILWR_PA_V3.md`):* `1/23` en `D+1 ET+clima` (`60,773.0 kWh`), `2/23` en `Rec/Dir sin clima ET` (7/8 horizontes), pero **colapsa en `IP` (`20/23`–`23/23`)** y en **`uci_492_trafico_i94` (`1,633.2` vs `375.6` de Huber)**. La ablación demostró que **retirar la localidad ($h = 10^6$) mejora en 4/4 escenarios** (`-11,822.7 kWh` en `IP+clima`).

### Familia F5 — Prototipos diagnósticos de mecanismos (`src/prototipos_mecanismos.py`)

17. **`GlobalHuberEquivariant` (`Ref_Huber_Global`, `A_Huber_Global`):**
    - *Formulación:* Huber simétrico ($\delta=1.35$) + $L_2$ uniforme sobre $(y - m_y)/\hat{\sigma}_y$ (mediana y MAD) resuelto con `L-BFGS-B`. Referencia base equivariante.
18. **`StudentTARDRegressor` (`StudentT_ARD`, `StudentT_NoARD`):**
    - *Formulación:* Regresión Student-$t$ ($\nu=4.0$) vía EM con precisiones por variable $\alpha_j$ (ARD) y precisión global de ruido $\tau$ actualizada en el bucle EM.
    - *Evidencia:* Líder en `D+1` limpio (`59,592.9` ET+clima, `60,167.9` IP+clima), pero **0 % de convergencia** en `IP+clima` en 200 iteraciones y **colapso de `-33.91 %` bajo 10 % de atípicos** (`sensibilidad_d1.csv`).
19. **`AsymmetricMonotoneHuberRegressor` (`Mono_Huber_Sym`, `Mono_Huber_Asym`):**
    - *Formulación:* Huber asimétrica ($\tau_{\mathrm{asym}}$) + $L_2$ diferenciada ($\tau_{\mathrm{mem}}, \tau_{\mathrm{meteo}}$) + proyección no negativa $\theta_j \ge 0$ vía FISTA con reinicio adaptativo.
    - *Evidencia:* `Mono_Huber_Asym` empeoró en **8/8 regímenes** frente a `Sym` y produjo deriva severa de sesgo en `Rec14d` (`MBE = -21,649 kWh`). En cambio, `Mono_Huber_Sym` tuvo `100 %` de convergencia, resistió `10 %` de atípicos y mejoró significativamente en `D+1 IP` (`p_holm <= 0.0112`).
20. **`causal_ewma_cf` / `causal_kalman_cf` (`Nivel_EWMA`, `Nivel_Kalman_Conv`, `Nivel_Kalman_Rob`):**
    - *Formulación:* Filtros causales 1D tolerantes a `NaN` (EWMA o caminata aleatoria de Kalman convencional / Huber-robusta).
    - *Evidencia:* Superan a `MM30` en 4/4 regímenes sin clima (`-1.5 %` a `-5.1 %`), pero pierden frente a regresión Huber global con variables meteorológicas; útiles solo como señal/ancla.

### Familia F6 — `SAHR`, `ASHR` y `SM-CFHR`

21. **`StructuredAdditiveHuberRegressor` (`SAHR`, prototipos `C`, `D`, `E`, `F`):**
    - *Código:* `InvML/src/modelo_aditivo_huber.py`.
    - *Formulación:* Extiende Huber equivariante MAD + $L_2$ diferenciada + monotonicidad $\theta_j \ge 0$ con bases bisagra por cuantiles $\max(0, z_j - t_{j,k})$, cribado residual ponderado por Huber de interacciones bilineales (solo en train) y anclaje opcional en Kalman causal (`F`).
    - *Evidencia:* `C_Huber_Spline` lideró `D+1 ET+clima` (`59,283.8`), pero colapsó en `D+1 IP` (`-27.94 %` en submuestra `50 %`). `F_Huber_Spline_KalmanRes` eliminó la deriva en `Rec14d IP+GEFSv12` (`86,934.4` vs `93,594.0` de `A`). En externos (`cpu_act`, `sulfur`, `trafico_i94`) mejoró `-1.6 %` a `-41.6 %` sobre Huber lineal, pero perdió `+27.2 %` a `+102.4 %` frente a árboles.
22. **`AdaptiveStructuredHuberRegressor` (`ASHR v1` / `ASHR v2`):**
    - *Código:* `InvML/src/adaptive_structured_huber.py`.
    - *Formulación:* Selector contextual (`espaciotemporal`, `intraplanta`, `tabular`) sobre malla de 5–6 configuraciones con CV interna causal (`v2` corrige `complexity_rank`, añade `gap >= horizon`, congela anclajes en bloque de validación y penaliza por estabilidad $\overline{\mathrm{MAE}} + 0.25\,\mathrm{SD}$ con umbral de parsimonia `0.01`).
    - *Evidencia (`D1`–`D3`):* `ASHR_v2_Estabilidad` gana `6/8` escenarios frente a bibliotecas (`-22.39 %` en `D+1 ET+clima`), pero **0/24 comparaciones frente a `Fijo_Lineal_Mono` son significativas (`p_holm >= 0.2816`)** y cuesta `4.8x–24x` más.
23. **`SM-CFHR` (`Fijo_Lineal_Mono` / `ASHR-Fixed` / `SMCFHRRegressor` / `SM-CFHR-HPO`):**
    - *Código:* `InvML/src/adaptive_structured_huber.py` (`selection="fixed"`), `sm-cfhr/src/sm_cfhr/estimator.py` (`SMCFHRRegressor`), `sm-cfhr/src/ashr_oof_pipeline/optimizacion_hiperparametros.py` (`SM-CFHR-HPO`).
    - *Formulación:* En espacio adimensional $CF$, minimiza sobre $(\theta_0, \theta)$ con $\theta_j \ge 0$ para $j \in \{\mathrm{cf30}, \mathrm{rad\_pron}\}$:
      $$\frac{1}{n}\sum_{i=1}^n \rho_\delta\!\left(\tilde{c}_i - \theta_0 - z_i^\top \theta\right) + \frac{\alpha_{\mathrm{lin}}}{2}\sum_{j \in G_{\mathrm{lin}}} \theta_j^2 + \frac{\alpha_{\mathrm{meteo}}}{2}\sum_{j \in G_{\mathrm{meteo}}} \theta_j^2$$
      donde $\tilde{c}_i = (c_i - m_c)/s_c$ (mediana/MAD), $\delta=1.35$, $\alpha_{\mathrm{lin}}=0.01$, $\alpha_{\mathrm{meteo}}=0.10$, resuelto con `L-BFGS-B` analítico en NumPy/SciPy puro.
    - *Evidencia:* En desarrollo `D1`–`D3`, `Fijo_Lineal_Mono` logra **`7/8` victorias frente a la mejor biblioteca** (`59,803.6` en `D+1 ET+clima`, `-22.16 %` vs `Lasso`; `83,272.3` en `Rec14d IP sin clima`; `77,701.6` en `Rec14d IP+GEFSv12`) en `0.21–8.96 s`. **Evaluación OOF definitiva (`Fixed` + `HPO`): NO EJECUTADA.**

---

## 6. Evolución entre versiones

```mermaid
flowchart TD
    V0["K1/W1 -> 12 Custom (kWh)<br/>WCFC líder IP+clima; RQRF líder ET+clima"] --> V1["CF-BRH (sklearn)<br/>Introduce espacio CF + damping 0.85"]
    V1 --> V2["R-ILWR-PA v3 (NumPy puro)<br/>Localidad gaussiana + anclaje global<br/>Ablación: localidad daña 4/4"]
    V2 --> V3["Prototipos Mecanismos<br/>Valida Huber MAD + Mono_Sym<br/>Descarta Asym y StudentT_ARD"]
    V3 --> V4["SAHR (A-F)<br/>Splines + interacciones + Kalman"]
    V4 --> V5["ASHR v1 -> ASHR v2<br/>Corrige rank y congelamiento CV"]
    V5 --> V6["SM-CFHR (Fijo_Lineal_Mono)<br/>Congelado v1.1 / v1.0.3-polyform<br/>+ 26 teoremas Lean 4"]
```

---

## 7. Comparaciones disponibles

| Bloque comparativo | Modelos comparados bajo protocolo idéntico | Escenarios cubiertos | Estatus |
|---|---|---|---|
| **Benchmark oficial + `CF-BRH` + `R-ILWR-PA v3`** | `22` benchmarks + `CF-BRH` + `R-ILWR-PA v3` | `28` escenarios solares (`D+1`, `Rec`, `Dir`, `Rec GEFSv12`) | **Completado** (exploratorio) |
| **Desarrollo `D1`–`D3` (`Prototipos`, `SAHR`, `ASHR v1/v2`, `Fijo`)** | `MM30`, `A_Huber`, `Fijo_Lineal_Mono`, `ASHR v1/v2`, `SAHR A-F`, prototipos | `8` escenarios (`4` `D+1` + `4` `Rec14d` en `19` orígenes `D1`–`D3`) | **Exploratorio (`EXPLORATORIO_DESARROLLO`)** |
| **Externos independientes / examinados** | `R-ILWR-PA v3`, `SAHR`, `ASHR`, `Huber`, `Ridge`, `BayesianRidge`, `RF`, `HGB`, `XGB` | `uci_492_trafico_i94`, `openml_44145_sulfur`, `openml_44132_cpu_act` | **Completado** (independiente en `R-ILWR-PA`) |
| **OOF definitivo `SM-CFHR` (`Fixed` + `HPO`)** | `SM-CFHR-Fixed`, `SM-CFHR-HPO` vs `22` benchmarks | `28` escenarios oficiales | **NO EJECUTADO** |

---

## 8. Resultados y procedencia

| Modelo / Experimento | Métrica representativa verificada (`MAE_macro_kWh` salvo indicación) | Archivo fuente en disco |
|---|---|---|
| `CF-BRH` (`D+1 ET+clima`) | `60,299.5` (`1/23`, `-21.5 %` vs `Lasso 76,830.9`) | `InvML/resultados/evaluacion_cf_brh/resumen_cf_brh_28_escenarios.csv` |
| `R-ILWR-PA v3` (`D+1 ET+clima` / `IP+clima`) | `60,773.0` (`1/23`) / `78,473.3` (`22/23`); sin localidad (`h=10^6`): `60,053.9` / `66,650.5` | `InvML/resultados/evaluacion_rilwr_pa_v3/resumen_rilwr_pa_28_escenarios.csv`, `ablacion/ablacion_d1_resumen.csv` |
| `StudentT_ARD` (`atipicos_10pct` `ET+clima`) | `-33.91 %` (`StudentT_NoARD`) / `-15.12 %` (`StudentT_ARD`) vs `Ref_Huber` | `InvML/resultados/diagnostico_mecanismos/sensibilidad_d1.csv` |
| `SAHR F_Kalman` (`Rec14d IP+GEFSv12`) | `86,934.4` (vs `A_Huber = 93,594.0`, `MM30 = 91,163.0`) | `InvML/resultados/desarrollo_competitivo/resumen_solar_prototipos.csv` |
| `Fijo_Lineal_Mono` (`D1`–`D3`, `8` esc.) | `59,803.6` (`D+1 ET+c`), `61,297.1` (`D+1 IP+c`), `83,272.3` (`Rec14d IP`), `77,701.6` (`Rec14d IP+GEFS`) | `InvML/resultados/auditoria_final_adaptatividad/resumen_comparativo_adaptatividad.csv` |
| `ASHR_v2_Estabilidad` (`D1`–`D3`, `8` esc.) | `59,627.2` (`D+1 ET+c`), `60,038.4` (`D+1 IP+c`), `83,772.2` (`Rec14d IP`), `78,757.3` (`Rec14d IP+GEFS`) | `InvML/resultados/auditoria_selector_ashr/comparacion_8_escenarios_selector.csv` |
| `CRNM` (`D1`–`D3` normalizado) | `0.03492` (vs `K1 = 0.03466`, `RF = 0.03631`) | `InvML/resultados/crnm_prototipo/resumen_desarrollo.csv` |

---

## 9. Modelos descartados

| Modelo / Variante | Causa técnica verificada del descarte |
|---|---|
| **`R-ILWR-PA v3`** | La localidad ($h \le 3$) perjudicó en `4/4` escenarios `D+1` en ablación; colapso en `IP` ($p=17, n\approx 500$) y colapso en `uci_492` por falta de equivarianza de escala en $y$. |
| **`StudentTARDRegressor`** | `0 %` de convergencia EM en `IP+clima` (`200` iter.) y colapso hasta `-33.91 %` bajo `10 %` de atípicos por acoplamiento de $\tau$ en EM. |
| **`AsymmetricMonotoneHuberRegressor` (`Asym`)** | Empeora frente a la pérdida simétrica en `8/8` regímenes e induce deriva severa de sesgo en `Rec14d` (`MBE = -21,649 kWh`). |
| **`Nivel_Kalman_Rob` / `Nivel_EWMA` independientes** | Superan a `MM30` sin clima, pero pierden frente a regresión Huber global con variables exógenas. |
| **`C_Huber_Spline` / `E_Huber_Spline_Inter` en `IP`** | Sobreajustan en muestras cortas (`-27.94 %` bajo submuestreo `50 %`). |
| **`ASHR v1/v2` (selector como modelo principal)** | `0/24` mejoras significativas sobre `Fijo_Lineal_Mono` (`p_holm >= 0.2816`), coste `4.8x–24x` mayor y degradación en `Rec14d IP`. |
| **`ABGPR` / `CRNM`** | `ABGPR` limitado por $O(n^3)$ (`91,275.8 kWh`); `CRNM` no superó a `K1` (`0.03492` vs `0.03466`). |

---

## 10. Modelos cuya implementación no puede verificarse completamente

1. **`TWE`, `ARPR`, `EWT-M5` (`notebooks/legacy/actuales/25..27`):** Prototipos de transferencia (carga, eólica, gas) archivados en `legacy`; no fueron auditados línea a línea ni promovidos a `src/` ni integrados a `resultados/`.
2. **Versiones intermedias de los 12 custom en notebooks `01`–`23`:** Pueden diferir en detalles menores de preprocesamiento respecto a la versión consolidada en `produccion_multihorizonte.py` (auditada en `AUDITORIA_22_BENCHMARKS.md`).
3. **`SM-CFHR-Fixed` y `SM-CFHR-HPO` en OOF definitivo:** Código y pruebas `47/47` verificados, pero **no existen archivos de salida OOF ejecutados** (`resultados/evaluacion_ashr_oof/` no existe).

---

## 11. Configuraciones seleccionadas

- **Configuración principal congelada (`SM-CFHR` / `Fijo_Lineal_Mono`):**
  - Fuente: `InvML/experiments/config_ashr_congelada.json`, `sm-cfhr/src/sm_cfhr/estimator.py`.
  - Parámetros: `selection="fixed"`, `n_knots=0`, `max_interactions=0`, `anchor="none"`, `lead_damp=1.0`, `delta=1.35`, `structured=True`, `alpha_lin=0.01`, `alpha_meteo=0.10`, `use_mono=True` (`cf30 >= 0`, `rad_pron >= 0`), `max_iter=400`, `tol=1e-7`, `random_state=2026`.
- **Espacio `SM-CFHR-HPO` (complementario):**
  - Fuente: `sm-cfhr/src/ashr_oof_pipeline/optimizacion_hiperparametros.py` (`v1.0.3-exact-recursive-state`).
  - Optuna TPE (`B = 25` trials, `n_inner_splits = 3`, `embargo_days = 30`): `delta` $\in [0.5, 3.0]$, `alpha_lin` $\in [10^{-4}, 1.0]$ (log), `alpha_meteo` $\in [10^{-3}, 10.0]$ (log cuando `weather_on=True`).
- **Ablación adaptativa documentada:** `ASHR_v2_Estabilidad` (`selection="internal_cv_v2"`, `stability_weight=0.25`, `parsimony_tol=0.01`).

---

## 12. Limitaciones

1. **Capacidad representacional lineal/aditiva:** No iguala a ensambles de árboles (`Random Forest`, `HistGradientBoosting`) en relaciones tabulares fuertemente no lineales o interacciones de orden alto.
2. **Dependencia de una normalización de escala válida:** Requiere una cota/capacidad positiva conocida (`cap_MW > 0`) y pierde el punto de ruptura del 50 % si `MAD = 0` y recurre a `std`.
3. **Estimación puntual sin incertidumbre nativa:** `SMCFHRRegressor` entrega predicción puntual en $[0, 1]$; intervalos conformales o bootstrap deben añadirse externamente.
4. **Pendiente confirmatorio:** Falta ejecutar el OOF definitivo para validar `SM-CFHR` en los 28 escenarios completos.

---

## 13. Matriz de transferibilidad

| Modelo / Familia | Predicción de demanda (SOBUSA) | Simulación de transporte (SOBUSA) | Políticas de despacho (SOBUSA) | Transferibilidad global | Adaptación requerida |
|---|---|---|---|---|---|
| **`SM-CFHR` (`Fijo_Lineal_Mono`)** | Muy útil (baseline/modelo interpretable normalizado por capacidad de ruta) | Útil como predictor causal libre de fugas acoplado | Útil como insumo estable | **Alta** | Definir denominador de capacidad operativa y signos monótonos por ruta/franja. |
| **`GlobalHuberEquivariant`** | Útil como referencia robusta base | Neutral | Neutral | **Alta** | Ninguna estructural; solo estandarización causal. |
| **`causal_kalman_cf` / `KLAC` / `ELAC`** | Útil como filtro de nivel/tendencia causal en tiempo real | Útil para estimar estado latente de demanda | Útil como señal de estado | **Media–Alta** | Ajustar varianzas $q/r$ o $\alpha_{\mathrm{ewma}}$ a frecuencia horaria/diaria de demanda. |
| **`CF-BRH` / `WCFC`** | Referencia útil de ensamble lineal-robusto | Requiere `lead_damp` en rollouts | Neutral | **Media** | Sustituir wrappers `sklearn` si se exige implementación propia. |
| **`SAHR` (`n_knots > 0`)** | Útil solo si hay no linealidades suaves y alta muestra | Riesgo de sobreajuste en rollouts | Neutral | **Media–Baja** | Contrastar siempre frente a `HistGradientBoosting`/`RF`. |
| **`ASHR` selector (`v1/v2`)** | No recomendado por coste/varianza | No recomendado | No recomendado | **Baja** | Solo tras demostrar ganancia significativa sobre versión fija. |
| **`R-ILWR-PA v3` / `StudentT_ARD` / `Mono_Asym` / `ABGPR` / `CRNM`** | No trasladar | No trasladar | No trasladar | **Nula / Negativa** | Evitar por fallos documentados de escala, atípicos o sesgo. |

---

## 14. Candidatos potencialmente útiles para SOBUSA

1. **`SM-CFHR` (`Fijo_Lineal_Mono`):** Primer candidato como modelo paramétrico interpretable, robusto a días atípicos y transferible entre rutas de distinto tamaño mediante normalización adimensional por capacidad de oferta.
2. **`causal_kalman_cf` (como generador de característica/nivel causal):** Útil para rastrear el nivel reciente de demanda por ruta cuando existen huecos o fallos de conteo, alimentando al modelo principal (no como predictor aislado).
3. **`SAHR` estructurado (como ablación aditiva):** Útil para explorar efectos suaves de calendario/hora frente a `SM-CFHR` lineal, siempre contrastado contra `HistGradientBoosting` / `Random Forest` si el problema de demanda es fuertemente no lineal.

---

## 15. Modelos que no conviene trasladar

1. **`R-ILWR-PA v3`:** Descartado por maldición de dimensionalidad en localidad gaussiana y falta de equivarianza de escala en $y$.
2. **`StudentTARDRegressor` (EM crudo):** Descartado por colapso severo (`-33.91 %`) bajo atípicos agrupados y fallos de convergencia.
3. **`AsymmetricMonotoneHuberRegressor` (`Asym`):** Descartado por deriva acumulativa de sesgo en rollouts multi-paso; la asimetría de costos debe modelarse en la política de despacho, no en el pronóstico puntual.
4. **`ABGPR` y `CRNM`:** Descartados por complejidad $O(n^3)$ y falta de ventaja empírica.

---

## 16. Conclusiones

La trayectoria algorítmica de `InvML` $\rightarrow$ `SM-CFHR` muestra una depuración progresiva desde `12` heurísticas residuales en `kWh` hacia un estimador convexo único (`SM-CFHR`) cuya fuerza proviene de la **adimensionalización física**, la **robustez Huber escalada por MAD**, la **regularización $L_2$ estructurada** y la **monotonicidad**, más que de arquitecturas locales o selectores complejos. Para **SOBUSA**, `SM-CFHR` y el filtro causal de Kalman constituyen los principales activos algorítmicos reutilizables, siempre acompañados de comparación directa contra ensambles de árboles cuando predominen no linealidades complejas y respetando el cierre pendiente de la evaluación confirmatoria OOF.
