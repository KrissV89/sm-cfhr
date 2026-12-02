# Índice de cuadernos de SM-CFHR

**Autores del proyecto:** Enmanuel David Diaz Molinares (`KrissV89`) y Jesús David Arévalo Montilla (`BuggedSpaceman` / `YisusParker`).

Este directorio reúne los cuadernos `.ipynb` vigentes y experimentales del proyecto **SM-CFHR** (*Structured Monotone Capacity-Factor Huber Regressor*).

---

## 1. Cuadernos principales (`actuales/` — Clase A)

Estos **4 cuadernos ejecutados** (junto con las páginas introductorias de presentación y formulación en [`sitio/intro.md`](../sitio/intro.md) y [`sitio/01_modelo.md`](../sitio/01_modelo.md)) conforman el núcleo de la entrega académica y del Jupyter Book publicado en `https://krissv89.github.io/sm-cfhr/`:

| Cuaderno | Propósito científico | Celdas (md / code) | Salidas | Generador / código asociado |
|---|---|---:|---|---|
| [`actuales/01_analisis_exploratorio_datos.ipynb`](actuales/01_analisis_exploratorio_datos.ipynb) | EDA completo de las 17 plantas (`12,756` registros, cobertura, anomalías `horas_xm <= 6`, ampliaciones de capacidad, irradiación, `ACF`, dependencia espacial). | 44 (30 / 14) | 11 PNG | [`scripts/eda/generar_notebook_eda.py`](../scripts/eda/generar_notebook_eda.py), [`src/sm_cfhr/eda.py`](../src/sm_cfhr/eda.py) |
| [`actuales/02_entrenamiento_y_protocolo_oof.ipynb`](actuales/02_entrenamiento_y_protocolo_oof.ipynb) | Documentación técnica y salidas congeladas del entrenamiento (`SM-CFHR` y 22 referencias), validación causal anidada, telemetría `Fixed` vs `HPO` (`499.75 s` vs `29,550.29 s`), ensayos Optuna y resultados de los 28 escenarios (solo lectura). | 17 (9 / 8) | 10 PNG | [`scripts/evaluacion/generar_notebook_entrenamiento.py`](../scripts/evaluacion/generar_notebook_entrenamiento.py) |
| [`actuales/evaluacion_cientifica_ashr_oof.ipynb`](actuales/evaluacion_cientifica_ashr_oof.ipynb) | Evaluación definitiva fuera de muestra (OOF) de `SM-CFHR-Fixed` y `SM-CFHR-HPO` en 28 escenarios frente a 22 modelos de referencia (`14,625` unidades/variante), ablaciones, conformidad y limitaciones. | 30 (16 / 14) | 15 PNG | [`scripts/evaluacion/generar_notebook_ashr.py`](../scripts/evaluacion/generar_notebook_ashr.py) |
| [`actuales/auditoria_inferencia_estadistica.ipynb`](actuales/auditoria_inferencia_estadistica.ipynb) | Auditoría estadística independiente (`v2.0.0`): reconciliación de `MAE_macro`, `DM-HLN-HAC` con blocos disjuntos, Holm, `SPA`/`MCS` (`arch 8.0.0`), `MAE_CF_macro` y sensibilidad `T_eff`. | 9 (5 / 4) | 4 PNG | [`scripts/evaluacion/generar_notebook_auditoria_inferencia.py`](../scripts/evaluacion/generar_notebook_auditoria_inferencia.py) |

> Guía de reproducción sin reentrenar (Nivel A): [`actuales/README_REPRODUCCION_ASHR.md`](actuales/README_REPRODUCCION_ASHR.md).

---

## 2. Cuadernos experimentales originales (`experimentos/` — Clase B)

Contiene los **6 cuadernos ejecutados originales** del benchmark común de producción diaria ($D+1$, 22 procedimientos de referencia sobre `D1`–`D3`, 2026-11-21), recuperados íntegros desde `resultados/benchmark_produccion_definitivo/notebooks_ejecutados/`:

- [`experimentos/37_benchmark_espaciotemporal_con_meteorologia.ipynb`](experimentos/37_benchmark_espaciotemporal_con_meteorologia.ipynb)
- [`experimentos/38_benchmark_espaciotemporal_sin_meteorologia.ipynb`](experimentos/38_benchmark_espaciotemporal_sin_meteorologia.ipynb)
- [`experimentos/39_benchmark_intraplanta_con_meteorologia.ipynb`](experimentos/39_benchmark_intraplanta_con_meteorologia.ipynb)
- [`experimentos/40_benchmark_intraplanta_sin_meteorologia.ipynb`](experimentos/40_benchmark_intraplanta_sin_meteorologia.ipynb)
- [`experimentos/41_analisis_consolidado_benchmark_produccion.ipynb`](experimentos/41_analisis_consolidado_benchmark_produccion.ipynb)
- [`experimentos/42_comparacion_ganadores_significancia.ipynb`](experimentos/42_comparacion_ganadores_significancia.ipynb)

Detalle completo y hashes SHA-256 en [`experimentos/README.md`](experimentos/README.md).

---

## 3. Registro histórico (`historicos/` — Clase C)

Trazabilidad de versiones anteriores (`v1.0.0`/`v1.0.1`), copias de `book/` y cuadernos previos de `invML` en [`historicos/README.md`](historicos/README.md).

---

## 4. Trazabilidad entre presentación de resultados y ejecución original

Los cuadernos principales (`evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb`) **consumen artefactos OOF e inferencia ya congelados** (`resultados/evaluacion_ashr_oof/` y `resultados/inferencia_revision_independiente_v2/`); no ejecutan el entrenamiento durante su lectura. La ejecución original se distribuye así:

| Aspecto del estudio | Dónde se presenta | Dónde se ejecutó originalmente (código / cuaderno) |
|---|---|---|
| Obtención y exploración de datos | `actuales/01_analisis_exploratorio_datos.ipynb` | [`src/sm_cfhr/eda.py`](../src/sm_cfhr/eda.py), [`docs/paper_sm_cfhr/scripts/generate_eda_figures.py`](../docs/paper_sm_cfhr/scripts/generate_eda_figures.py) |
| Formulación del modelo | [`sitio/01_modelo.md`](../sitio/01_modelo.md), [`docs/paper_sm_cfhr/main.tex`](../docs/paper_sm_cfhr/main.tex) | [`src/adaptive_structured_huber.py`](../src/adaptive_structured_huber.py), [`src/sm_cfhr/estimator.py`](../src/sm_cfhr/estimator.py) |
| Entrenamiento 22 referencias $D+1$ | `actuales/evaluacion_cientifica_ashr_oof.ipynb` | **`experimentos/37`–`40`** + [`scripts/evaluacion/produccion_intraplanta.py`](../scripts/evaluacion/produccion_intraplanta.py) |
| Entrenamiento 22 referencias multihorizonte (24 escenarios) | `actuales/evaluacion_cientifica_ashr_oof.ipynb` | Scripts Python [`produccion_multihorizonte.py`](../scripts/evaluacion/produccion_multihorizonte.py), [`produccion_multihorizonte_directo.py`](../scripts/evaluacion/produccion_multihorizonte_directo.py), [`produccion_multihorizonte_clima.py`](../scripts/evaluacion/produccion_multihorizonte_clima.py) |
| Entrenamiento OOF `SM-CFHR` (`Fixed` + `HPO` Optuna) | `actuales/evaluacion_cientifica_ashr_oof.ipynb` | [`scripts/ejecutar_oof_paralelo.py`](../scripts/ejecutar_oof_paralelo.py) + [`src/ashr_oof_pipeline/`](../src/ashr_oof_pipeline/) + [`src/sm_cfhr/parallel/`](../src/sm_cfhr/parallel/) |
| Validación causal, OOF y métricas | `actuales/evaluacion_cientifica_ashr_oof.ipynb` | [`src/ashr_oof_pipeline/oof_runner.py`](../src/ashr_oof_pipeline/oof_runner.py), [`scripts/evaluacion/ejecutar_etapas_post_oof.py`](../scripts/evaluacion/ejecutar_etapas_post_oof.py) |
| Pruebas estadísticas (`DM-HLN-HAC`, Holm, `SPA`, `MCS`) | `actuales/auditoria_inferencia_estadistica.ipynb` | [`scripts/evaluacion/ejecutar_revision_independiente_v2.py`](../scripts/evaluacion/ejecutar_revision_independiente_v2.py), [`scripts/evaluacion/ejecutar_auditoria_inferencia.py`](../scripts/evaluacion/ejecutar_auditoria_inferencia.py) |
| Conclusiones y limitaciones | `actuales/evaluacion_cientifica_ashr_oof.ipynb`, [`sitio/05_limitaciones_reproducibilidad.md`](../sitio/05_limitaciones_reproducibilidad.md) | [`docs/revisiones/INVENTARIO_FINAL_NOTEBOOKS_LIHKI.md`](../docs/revisiones/INVENTARIO_FINAL_NOTEBOOKS_LIHKI.md) |
