# Estructura de la documentación de SM-CFHR

La documentación está en tres niveles, según a quién va dirigida:

## Nivel A — Publicación científica
Para lectores externos: problema, formulación, diseño experimental sin fuga de información, resultados, discusión y limitaciones.
- [`docs/paper_sm_cfhr/main.tex`](paper_sm_cfhr/main.tex) y [`main.pdf`](paper_sm_cfhr/main.pdf): manuscrito científico principal.
- [`docs/paper_sm_cfhr/suplemento.tex`](paper_sm_cfhr/suplemento.tex) y [`suplemento.pdf`](paper_sm_cfhr/suplemento.pdf): material suplementario (demostraciones completas, formalización en Lean 4, inventarios de flota/escenarios/referencias, telemetría computacional y notas técnicas).
- [`docs/paper_sm_cfhr/sections/`](paper_sm_cfhr/sections/), [`figures/`](paper_sm_cfhr/figures/), [`bibliography/`](paper_sm_cfhr/bibliography/).
- [`notebooks/actuales/01_analisis_exploratorio_datos.ipynb`](../notebooks/actuales/01_analisis_exploratorio_datos.ipynb): análisis exploratorio de datos (EDA), reconstruido.
- [`notebooks/actuales/02_entrenamiento_y_protocolo_oof.ipynb`](../notebooks/actuales/02_entrenamiento_y_protocolo_oof.ipynb): algoritmos, protocolo OOF y salidas congeladas del entrenamiento.
- [`notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb`](../notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb): evaluación fuera de muestra (cuaderno principal).

## Nivel B — Documentación técnica y de reproducibilidad
Instalación, importación de datos, pruebas y reproducción de resultados.
- [`README.md`](../README.md): visión general, instalación, reproducción y licencia.
- [`PROVENANCE.md`](../PROVENANCE.md): linaje criptográfico, huellas SHA-256 y separación de licencias.
- [`notebooks/README.md`](../notebooks/README.md): índice general de cuadernos principales, experimentales y trazabilidad de ejecución.
- [`notebooks/actuales/README_REPRODUCCION_ASHR.md`](../notebooks/actuales/README_REPRODUCCION_ASHR.md): reproducción de resultados y cuadernos sin reentrenar.
- [`src/sm_cfhr/README.md`](../src/sm_cfhr/README.md): referencia de la API `scikit-learn` (`SMCFHRRegressor`).
- [`data/README.md`](../data/README.md) y [`benchmarks/README.md`](../benchmarks/README.md): esquema de datos y referencias externas.
- [`docs/reproducibilidad/CONDICIONES_COMPUTACIONALES_OOF.md`](reproducibilidad/CONDICIONES_COMPUTACIONALES_OOF.md): entorno computacional y telemetría de ejecución.

## Nivel C — Historial interno de desarrollo y auditorías
Registros históricos, auditorías intermedias y revisiones. Se conservan como trazabilidad; no describen el estado actual del estudio.
- [`docs/revisiones/`](revisiones/): informes de auditoría estadística, matriz conceptual/editorial, inventario de cuadernos ([`INVENTARIO_NOTEBOOKS_SM_CFHR.md`](revisiones/INVENTARIO_NOTEBOOKS_SM_CFHR.md)) y protocolos de trazabilidad.
- [`notebooks/experimentos/`](../notebooks/experimentos/) y [`notebooks/historicos/`](../notebooks/historicos/): cuadernos originales ejecutados del benchmark $D+1$ (`37`–`42`) y registro histórico.
- [`docs/auditoria_entregable3/`](auditoria_entregable3/), [`docs/auditoria_preflight_final/`](auditoria_preflight_final/), [`docs/investigacion/`](investigacion/).
- [`docs/paper_sm_cfhr/`](paper_sm_cfhr/) (`AUDITORIA_*`, `INFORME_*`, `MATRIZ_*`, `PROPUESTA_*`).
- [`experiments/protocolo.md`](../experiments/protocolo.md), [`notebooks/actuales/auditoria_inferencia_estadistica.ipynb`](../notebooks/actuales/auditoria_inferencia_estadistica.ipynb), [`book/`](../book/), [`dashboard/`](../dashboard/).
- [`archive/experimentos_no_autorizados_cf_benchmarks/`](../archive/experimentos_no_autorizados_cf_benchmarks/): campaña experimental *post hoc* no autorizada; aislada y excluida del estudio oficial.
