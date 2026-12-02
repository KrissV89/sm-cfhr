# Registro de cuadernos históricos y versiones anteriores

Por política de no duplicación, en esta carpeta no se almacenan copias obsoletas ni borradores sin ejecutar ya preservados en el historial Git o en worktrees anteriores. A continuación se documenta su trazabilidad exacta:

| Referencia histórica | Ubicación / origen | Commit / fecha | Estado y motivo de clasificación histórica (`C` / `D`) |
|---|---|---|---|
| `evaluacion_cientifica_ashr_oof.ipynb` (`v1.0.1`) | `sm-cfhr-paper-worktree/notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb` | `c13d92f` (2026-11-23) | Plantilla previa sin ejecutar (`36` celdas, `0/16` ejecutadas, `0` figuras), anterior a la reconstrucción editorial `v3.0.0` y a `notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb`. |
| `evaluacion_cientifica_ashr_oof.ipynb` (`v1.0.0`) | Historial Git de `sm-cfhr-paper-worktree` | `18a9f89` (2026-11-23) | Versión pre-OOF ejecutada sobre desarrollo (`36` celdas, `16/16` ejecutadas, `0` figuras), sustituida por la evaluación OOF definitiva (`28` escenarios). |
| Versiones previas en `sm-cfhr` (`v3.0.0` y cierre `F01–F22`) | Historial Git de `sm-cfhr` | `f02eefc` (2026-11-26) a `b8f121c` (2026-11-27) | Revisiones anteriores de `evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb` previas a la depuración editorial `045e704` (2026-12-01). |
| `book/02_analisis_exploratorio_datos.ipynb` | [`book/02_analisis_exploratorio_datos.ipynb`](../../book/02_analisis_exploratorio_datos.ipynb) | `f7f54a1` (2026-12-01) | Copia para el Jupyter Book 2 heredado (`book/`, Nivel C), equivalente al EDA de `notebooks/actuales/01_analisis_exploratorio_datos.ipynb` (solo difiere en el encabezado de la celda `0`). |
| Cuadernos previos `01`–`36` y `43`–`57` (`invML`) | Fase previa fuera de las 5 carpetas autorizadas | Noviembre 2026 | Incluye prototipos iniciales (`K1`/`W1`, `CF-BRH`, `R-ILWR-PA`, EDA original `#02`). No residen en las 5 carpetas autorizadas; su metodología y resultados vigentes fueron consolidados en [`docs/metodologia/METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`](../../docs/metodologia/METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md). |

Para los cuadernos experimentales originales $D+1$ ejecutados (`37`–`42`), véase [`../experimentos/README.md`](../experimentos/README.md). Para los cuadernos vigentes de la entrega principal, véase [`../README.md`](../README.md).
