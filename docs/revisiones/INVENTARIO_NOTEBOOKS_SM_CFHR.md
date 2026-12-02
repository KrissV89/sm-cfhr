# Inventario y trazabilidad de cuadernos científicos — SM-CFHR

**Fecha de auditoría:** 2026-12-02  
**Repositorio canónico:** `https://github.com/KrissV89/sm-cfhr` (rama `main`)  
**Autores del proyecto:** Enmanuel David Diaz Molinares (`KrissV89`) y Jesús David Arévalo Montilla (`BuggedSpaceman` / `YisusParker`)

---

## 1. Estado del repositorio y estructura de publicación

1. **Integración en `main`:**
   - La rama `main` consolida el sitio publicado en GitHub Pages (<https://krissv89.github.io/sm-cfhr/>), los **4 cuadernos principales** en [`notebooks/actuales/`](../../notebooks/actuales/), los **6 cuadernos originales ejecutados del benchmark $D+1$ (`37`–`42`)** en [`notebooks/experimentos/`](../../notebooks/experimentos/) y los índices de trazabilidad en [`notebooks/README.md`](../../notebooks/README.md).
2. **Aclaración sobre los módulos introductorios y cuadernos principales:**
   - El bloque introductorio y de formulación del modelo son capítulos Markdown en [`sitio/intro.md`](../../sitio/intro.md) y [`sitio/01_modelo.md`](../../sitio/01_modelo.md) (complementados con [`sitio/05_limitaciones_reproducibilidad.md`](../../sitio/05_limitaciones_reproducibilidad.md)).
   - Los **4 cuadernos `.ipynb` principales** residen en [`notebooks/actuales/`](../../notebooks/actuales/): `01_analisis_exploratorio_datos.ipynb`, `02_entrenamiento_y_protocolo_oof.ipynb`, `evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb`.
   - El script [`sitio/preparar.sh`](../../sitio/preparar.sh) copia los cuadernos de `notebooks/actuales/` y `notebooks/experimentos/` a `sitio/` en tiempo de compilación (ignorados por `sitio/.gitignore`), acorta sus títulos H1 y adapta los enlaces para Sphinx; **los originales en `notebooks/` no se modifican**.

---

## 2. Alcance inspeccionado (5 carpetas autorizadas e historial Git)

| Fuente autorizada | Estado en disco | Qué se encontró |
|---|---|---|
| `sm-cfhr/` | Activo | **4 cuadernos principales** en `notebooks/actuales/`, **6 cuadernos experimentales ejecutados $D+1$ (`37`–`42`)** en `notebooks/experimentos/` (recuperados desde `resultados/benchmark_produccion_definitivo/notebooks_ejecutados/`), 1 copia heredada en `book/` (`02_analisis_exploratorio_datos.ipynb`) y copias efímeras de compilación en `sitio/` (ignoradas por `sitio/.gitignore`). Además: 0 `.ipynb_checkpoints`, 0 archivos `.zip`. |
| `sm-cfhr-paper-worktree/` | Activo (`paper/sm-cfhr-methodology`, `615a5af`) | **1 `.ipynb` en disco**: `notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb` (`v1.0.1`, commit `c13d92f`, sin ejecutar, 0 figuras) + 1 versión previa en historial Git (`18a9f89`, `v1.0.0`, pre-OOF, 0 figuras). |
| `sm-cfhr-lean4-worktree/` | Podado en disco (`prunable`, rama `formal/sm-cfhr-lean4`, `dfc4fb2`) | Verificado en el almacén Git compartido: contenía únicamente `v1.0.1` de `evaluacion_cientifica_ashr_oof.ipynb` (ya contabilizada). |
| `bibliografia_sm_cfhr/` | Activo (sin `.git`) | **0 `.ipynb`, 0 `.py`**. Contiene 162 PDFs bibliográficos y 6 archivos de verificación ya integrados en `docs/bibliografia/`. |
| `extraccion_metodologia_sm_cfhr/` | Ausente en disco | Sus 2 documentos (`CATALOGO_MODELOS_CUSTOM.md` y `METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`) ya están integrados en `docs/metodologia/`. |

---

## 3. Respuestas explícitas de auditoría y trazabilidad

1. **¿Cuántos cuadernos únicos relevantes existen?**  
   **10 cuadernos `.ipynb` únicos** científicamente vigentes o complementarios: **4 principales** (`notebooks/actuales/`) + **6 experimentales ejecutados $D+1$** (`notebooks/experimentos/37`–`42`), además de copias de compilación (`book/` y `sitio/`) y versiones históricas obsoletas en worktrees/Git.
2. **¿Dónde están?**  
   - **Principales (Clase A):** `sm-cfhr/notebooks/actuales/`.
   - **Experimentales $D+1$ recuperados (Clase B):** `sm-cfhr/notebooks/experimentos/` (procedentes de `resultados/benchmark_produccion_definitivo/notebooks_ejecutados/`).
   - **Copias de publicación (Clase D):** `sm-cfhr/book/02_analisis_exploratorio_datos.ipynb` y `sm-cfhr/sitio/*.ipynb`.
   - **Histórico en disco (Clase C):** `sm-cfhr-paper-worktree/notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb`.
3. **¿Cuáles son originales y cuáles son copias?**  
   - **Originales / canónicos:** los 4 cuadernos de `notebooks/actuales/` y los 6 cuadernos ejecutados `37`–`42` en `notebooks/experimentos/`.
   - **Copias:** `book/02_analisis_exploratorio_datos.ipynb` (copia del EDA para Jupyter Book 2) y las copias generadas por `sitio/preparar.sh` en `sitio/`.
4. **¿Dónde se realizaron los entrenamientos originales?**  
   - **22 modelos de referencia en $D+1$ (4 escenarios):** se entrenaron y evaluaron directamente en los cuadernos **`37`–`40`**, que invocan `scripts/evaluacion/produccion_intraplanta.py` (`run_spatiotemporal` y `run_intraplanta`).
   - **22 modelos de referencia multihorizonte (24 escenarios: `Rec sin clima 43–46`, `Directo sin clima 48–51`, `Rec con clima 53–56`):** se entrenaron mediante los scripts Python `scripts/evaluacion/produccion_multihorizonte.py`, `produccion_multihorizonte_directo.py` y `produccion_multihorizonte_clima.py` (verificado en `resultados/benchmark_multihorizonte*/horizonte_*_dias/manifest.json`).
   - **`SM-CFHR-Fixed` ($B=0$) y `SM-CFHR-HPO` ($B=25$ Optuna TPE) en los 28 escenarios (`14,625` unidades/variante):** se entrenaron mediante el coordinador paralelo `scripts/ejecutar_oof_paralelo.py` (`src/sm_cfhr/parallel/`, `src/ashr_oof_pipeline/`, `src/adaptive_structured_huber.py`), con telemetría registrada en `docs/reproducibilidad/CONDICIONES_COMPUTACIONALES_OOF.md` y documentada en `02_entrenamiento_y_protocolo_oof.ipynb`.
5. **¿Dónde se realizaron las evaluaciones?**  
   - Las evaluaciones consolidadas de $D+1$ (`37`–`40`) y contrastes de ganadores se realizaron en los cuadernos **`41`** y **`42`**.
   - Las métricas, ablaciones, conformidad y tabla OOF de `SM-CFHR` se calcularon con `scripts/evaluacion/ejecutar_etapas_post_oof.py`; la auditoría estadística `v2.0.0` (`MAE_macro`, `DM-HLN-HAC`, Holm, `SPA`/`MCS` con `arch 8.0.0`, `MAE_CF_macro`) se ejecutó con `scripts/evaluacion/ejecutar_revision_independiente_v2.py` y `scripts/evaluacion/ejecutar_auditoria_inferencia.py`.
   - Los cuadernos `02_entrenamiento_y_protocolo_oof.ipynb`, `evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb` consumen e interpretan esos artefactos congelados en modo solo lectura sin reentrenar.
6. **¿Cuáles conforman el paquete principal de entrega académica?**  
   Los **4 cuadernos principales** (`notebooks/actuales/`), los **6 cuadernos experimentales $D+1$** (`notebooks/experimentos/37`–`42`), las **3 páginas introductorias/metodológicas** de `sitio/` (`intro.md`, `01_modelo.md`, `05_limitaciones_reproducibilidad.md`) y el manuscrito en `docs/paper_sm_cfhr/`.
7. **¿Cuáles son históricos?**  
   `sm-cfhr-paper-worktree/notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb` (`v1.0.1` sin ejecutar y `v1.0.0` en Git), las versiones anteriores en Git de `sm-cfhr` (`f02eefc`–`b8f121c`), `book/02_analisis_exploratorio_datos.ipynb` (libro heredado K1/W1) y los cuadernos previos `01`–`36` / `43`–`57` de la fase `invML` (ausentes de las 5 carpetas autorizadas).
8. **¿Qué notebooks faltaban originalmente en el repositorio canónico?**  
   Faltaban los **6 cuadernos originales ejecutados `37`–`42`** (`resultados/benchmark_produccion_definitivo/notebooks_ejecutados/`), previamente excluidos por `.gitignore`, y un cuaderno que reuniera la documentación y salidas congeladas de entrenamiento (`02_entrenamiento_y_protocolo_oof.ipynb`).
9. **¿Qué archivos se recuperaron e incorporaron?**  
   Los **6 cuadernos `37`–`42`** copiados íntegros a [`notebooks/experimentos/`](../../notebooks/experimentos/) con paridad SHA-256 verificada, el cuaderno [`02_entrenamiento_y_protocolo_oof.ipynb`](../../notebooks/actuales/02_entrenamiento_y_protocolo_oof.ipynb) (generado por [`generar_notebook_entrenamiento.py`](../../scripts/evaluacion/generar_notebook_entrenamiento.py)) y los índices [`notebooks/README.md`](../../notebooks/README.md), [`notebooks/experimentos/README.md`](../../notebooks/experimentos/README.md) y [`notebooks/historicos/README.md`](../../notebooks/historicos/README.md).
10. **¿Qué aspectos residen fuera del repositorio público?**  
    - Los cuadernos previos `01`–`36` (incluido el EDA original `#02`, prototipos `K1`/`W1`, `CF-BRH`, `R-ILWR-PA`) y eventuales cuadernos `43`–`57` de `invML` no existen en las 5 carpetas autorizadas (la metodología transferible está consolidada en `docs/metodologia/METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`).
    - Los datasets primarios (XM, Open-Meteo, NOAA GEFSv12) y los 28 CSVs de referencia (`654.35 MB`) permanecen fuera de GitHub por licencias de redistribución y tamaño (`data/README.md`).
11. **¿Está completa la trazabilidad técnica del estudio?**  
    **Sí.** Los 10 pilares del estudio (datos/EDA, modelos, entrenamiento, validación causal, OOF, métricas, resultados, pruebas estadísticas, conclusiones y limitaciones) quedan cubiertos y trazados entre `notebooks/actuales/`, `notebooks/experimentos/`, `sitio/` y `scripts/`.

---

## 4. Tabla maestra de cuadernos

| # | Ruta exacta | Origen / rama | SHA-256 (12 hex) | Fecha | Celdas (md/code) | Contenido científico | Modelos | Datos requeridos | Experimentos | Resultados / figuras | Estado ejecución | Relación | Vigencia | Clase |
|---:|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|
| 1 | `notebooks/actuales/01_analisis_exploratorio_datos.ipynb` | `sm-cfhr` (`main`) | `039711d6fa09` | 2026-12-01 | 44 (30/14) | EDA cohorte 17 plantas (`12,756` filas), calidad, anomalías, ampliaciones, irradiación, ACF, dependencia espacial | N/A (EDA) | `base_planta_dia.csv`, `pronostico_diario.csv`, `pronostico_28d_gefs.csv` | Reconciliación EDA y figuras | 11 PNGs incrustados, 0 errores | 14/14 ejecutado | Generado por `generar_notebook_eda.py` | Vigente | **A** |
| 2 | `notebooks/actuales/02_entrenamiento_y_protocolo_oof.ipynb` | `sm-cfhr` (`main`) | `ce1b90c93786` | 2026-12-02 | 17 (9/8) | Documentación de algoritmos (`SM-CFHR` y 22 refs), validación causal anidada, telemetría `Fixed`/`HPO`, Optuna `B=25` y salidas congeladas (solo lectura) | `SM-CFHR` (`Fixed`, `HPO`) + 22 refs | `resultados/evaluacion_ashr_oof/`, `resultados/benchmark_multihorizonte*/`, `config_ashr_congelada.json` | Lectura de salidas congeladas (28 esc., `14,625` u/var) | 10 PNGs incrustados, 0 errores | 8/8 ejecutado | Generado por `generar_notebook_entrenamiento.py` | Vigente | **A** |
| 3 | `notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb` | `sm-cfhr` (`main`) | `a30c9f76a70f` | 2026-12-01 | 30 (16/14) | Evaluación OOF 28 escenarios (`Fixed` vs `HPO` vs 22 refs), ablaciones, conformidad, coste | `SM-CFHR` (`Fixed`, `HPO`) + 22 refs | `resultados/evaluacion_ashr_oof/`, `inferencia_revision_independiente_v2/` | Consolidación OOF congelada (`14,625` u/var) | 15 PNGs incrustados, 0 errores | 14/14 ejecutado | Generado por `generar_notebook_ashr.py` | Vigente | **A** |
| 4 | `notebooks/actuales/auditoria_inferencia_estadistica.ipynb` | `sm-cfhr` (`main`) | `83271e05bc82` | 2026-12-01 | 9 (5/4) | Reconciliación `MAE_macro`, `DM-HLN-HAC`, Holm, `SPA`/`MCS` `arch 8.0.0`, `MAE_CF_macro`, sensibilidad `T_eff` | `SM-CFHR-Fixed`, 9 bibliotecas, `MM30` | `resultados/inferencia_revision_independiente_v2/` | Recálculo inferencia v2.0.0 (bloques disjuntos) | 4 PNGs incrustados, 0 errores | 4/4 ejecutado | Generado por `generar_notebook_auditoria_inferencia.py` | Vigente | **A** |
| 5 | `notebooks/experimentos/37_benchmark_espaciotemporal_con_meteorologia.ipynb` | `sm-cfhr` (`main`) | `e6dfd4ab731f` | 2026-11-21 | 3 (1/2) | Benchmark $D+1$ `ET` con 5 variables meteorológicas | 22 refs (12 custom + 9 libs + `MM30`) | `base_planta_dia.csv`, `pronostico_diario.csv` | `run_spatiotemporal(weather_on=True)` (`D1`–`D3`) | `RQRF` `76,008.82`, 3 PNG, 4 HTML | 2/2 ejecutado | Alimenta `41`, `42` y `evaluacion_cientifica_ashr_oof` | Complementario | **B** |
| 6 | `notebooks/experimentos/38_benchmark_espaciotemporal_sin_meteorologia.ipynb` | `sm-cfhr` (`main`) | `e9a9152d5c82` | 2026-11-21 | 3 (1/2) | Benchmark $D+1$ `ET` sin meteorología | 22 refs | `base_planta_dia.csv`, `pronostico_diario.csv` | `run_spatiotemporal(weather_on=False)` (`D1`–`D3`) | `KLAC` `77,986.14`, 3 PNG, 4 HTML | 2/2 ejecutado | Alimenta `41`, `42` | Complementario | **B** |
| 7 | `notebooks/experimentos/39_benchmark_intraplanta_con_meteorologia.ipynb` | `sm-cfhr` (`main`) | `999b7b1c19d5` | 2026-11-21 | 3 (1/2) | Benchmark $D+1$ `IP` con 5 variables meteorológicas | 22 refs | `base_planta_dia.csv`, `pronostico_diario.csv` | `run_intraplanta(weather_on=True)` (`D1`–`D3`) | `WCFC` `57,457.53`, 3 PNG, 4 HTML | 2/2 ejecutado | Alimenta `41`, `42` | Complementario | **B** |
| 8 | `notebooks/experimentos/40_benchmark_intraplanta_sin_meteorologia.ipynb` | `sm-cfhr` (`main`) | `fa6d98151aeb` | 2026-11-21 | 3 (1/2) | Benchmark $D+1$ `IP` sin meteorología | 22 refs | `base_planta_dia.csv`, `pronostico_diario.csv` | `run_intraplanta(weather_on=False)` (`D1`–`D3`) | `ELAC` `77,730.85`, 3 PNG, 4 HTML | 2/2 ejecutado | Alimenta `41`, `42` | Complementario | **B** |
| 9 | `notebooks/experimentos/41_analisis_consolidado_benchmark_produccion.ipynb` | `sm-cfhr` (`main`) | `799bbbdb02e9` | 2026-11-21 | 3 (2/1) | Consolidación $D+1$ (`37`–`40`), Friedman y efecto clima + Holm | 22 refs en 4 escenarios $D+1$ | CSVs de `resultados/benchmark_produccion_definitivo/` | Consolidación y contrastes pareados clima | 7 PNG, 5 HTML | 1/1 ejecutado | Consolida `37`–`40` | Complementario | **B** |
| 10 | `notebooks/experimentos/42_comparacion_ganadores_significancia.ipynb` | `sm-cfhr` (`main`) | `c25c459c3daa` | 2026-11-21 | 10 (6/4) | Significancia 4 ganadores custom vs mejor biblioteca (Wilcoxon, IC95, Holm) | `RQRF`/`KLAC`/`WCFC`/`ELAC` vs `Lasso`/`BayesianRidge` | `predicciones.csv`, `metricas_globales.csv` | Prueba pareada exploratoria 4 pares | `0/4` sig. Holm ($p \ge 0{,}060$), 1 PNG, 2 HTML | 4/4 ejecutado | Complementa `41` | Complementario | **B** |
| 11 | `book/02_analisis_exploratorio_datos.ipynb` | `sm-cfhr` (`main`) | `0cdb3c1d28ae` | 2026-12-01 | 44 (30/14) | Copia del EDA para Jupyter Book 2 heredado (`book/`) | N/A | Igual que `#1` | Igual que `#1` | 11 PNGs | 14/14 ejecutado | Copia de `#1` (difiere solo H1 celda 0) | Heredado (Nivel C) | **D** |
| 12 | `sm-cfhr-paper-worktree/notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb` | `sm-cfhr-paper-worktree` (`c13d92f`) | `ac6c778e4d27` | 2026-11-23 | 36 (20/16) | Plantilla `v1.0.1` sin ejecutar de evaluación ASHR | `SM-CFHR` | N/A (sin salidas) | Ninguno | 0 figuras | 0/16 sin ejecutar | Antecesor histórico de `#3` | Obsoleto | **C** |

---

## 5. Verificaciones ejecutadas

| Verificación | Comando / herramienta | Resultado observado |
|---|---|---|
| Validez estructural (`nbformat` v4) | `nbformat.read(..., as_version=4)` + `nbformat.validate(...)` sobre los 10 cuadernos (`4` principales + `6` experimentales) | **PASS** (10/10 válidos, `nbformat v4.5`, `0` celdas con error). |
| Salidas e imágenes incrustadas | Inspección de celdas de código en los 10 cuadernos | **PASS** (`60` PNGs incrustados totales: `11 + 10 + 15 + 4` en principales y `3 + 3 + 3 + 3 + 7 + 1` en `37`–`42`). |
| Enlaces Markdown relativos | Verificación automática sobre `README.md`, `docs/README.md`, `notebooks/README.md`, `notebooks/experimentos/README.md`, `notebooks/historicos/README.md` e `INVENTARIO_NOTEBOOKS_SM_CFHR.md` | **PASS** (`0` enlaces rotos). |
| Suite `pytest` (`solarpv-eda`) | `python -m pytest tests/test_adaptive_structured_huber.py tests/test_selector_ashr_v2.py tests/test_bloqueadores_v1_1.py tests/test_notebook_editorial_integrity.py tests/test_notebook_audit_fixes.py tests/test_eda_reconstructed.py tests/test_auditoria_inferencia_v2.py -q` | **PASS** (`39 passed, 14 warnings in 100.17s`). |
| Compilación Jupyter Book 1 (`sitio/`) | `bash preparar.sh && jupyter-book build .` (`Jupyter-Book v1.0.4.post1`, `Sphinx v7.4.7`, `execute_notebooks: off`) | **PASS** (`build succeeded`, `0` errores, `0` advertencias; `index.html`, `02_entrenamiento_y_protocolo_oof.html` y `37`–`42` generados). |
