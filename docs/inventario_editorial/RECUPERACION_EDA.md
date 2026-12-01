# Recuperación y Reconstrucción del Cuaderno EDA — SM-CFHR

**Fecha:** 2026-12-01  
**Repositorio canónico:** `sm-cfhr` (rama `main`, base `9766ce2`)

---

## 1. Dónde se buscó

Se realizó una búsqueda exhaustiva dentro de las rutas autorizadas de SM-CFHR (sin inspeccionar repositorios ajenos):

| Carpeta o fuente autorizada | Alcance inspeccionado | Resultado sobre `.ipynb` EDA original |
|---|---|---|
| `sm-cfhr/` | Archivos rastreados, sin seguimiento e ignorados; historial Git completo, ramas (`main`, `origin/docs/revision-estilo`, `origin/docs/revision-guia-profesor`), etiquetas y `reflog`; cuadernos `notebooks/actuales/` y `resultados/benchmark_produccion_definitivo/notebooks_ejecutados/`; scripts y `book/`. | **Inexistente** como `.ipynb` independiente. Se localizaron `2` cuadernos actuales (`evaluacion_cientifica_ashr_oof.ipynb`, `auditoria_inferencia_estadistica.ipynb`) y `6` cuadernos históricos de benchmark (`37`–`42`). |
| `sm-cfhr-lean4-worktree/` | Directorio podado en disco (`prunable`); árbol completo de la rama `formal/sm-cfhr-lean4` (`dfc4fb2`) y `reflog` en el repositorio padre (`structured-monotone-capacity-factor-huber-regressor`). | **Inexistente.** Solo contiene `evaluacion_cientifica_ashr_oof.ipynb` además de `book/02_datos.md` y `dashboard/pages/eda.py`. |
| `sm-cfhr-paper-worktree/` | Directorio activo (`615a5af` en `paper/sm-cfhr-methodology`) y archivos sin seguimiento en `docs/paper_sm_cfhr/`. | **Inexistente.** Contiene `evaluacion_cientifica_ashr_oof.ipynb`, `book/02_datos.md`, `dashboard/pages/eda.py` y `docs/paper_sm_cfhr/appendices/D_eda_complementario.tex`. |
| `bibliografia_sm_cfhr/` | Totalidad de archivos (`162` PDFs en `papers/`, `bibliography.bib`, `AUDITORIA_BIBLIOGRAFICA.md` y `5` CSVs). | **Inexistente.** Sin archivos `.ipynb`, `.py` o fuentes Jupytext de EDA. |
| `extraccion_metodologia_sm_cfhr/` | Directorio ausente en disco; inspeccionados sus `2` documentos integrados en `sm-cfhr/docs/metodologia/` (`CATALOGO_MODELOS_CUSTOM.md` y `METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`). | **Inexistente.** Confirma que el EDA original (*cuaderno 02*) ocurrió en la fase `InvML` (noviembre 2026) y sus salidas se incorporaron en el manuscrito, el libro y el tablero. |

También se verificaron archivos `.zip` dentro de las carpetas autorizadas (`0` encontrados) y posibles archivos Jupytext `.md`/`.py` (`book/02_datos.md`, `06_validacion.md`, `07_evaluacion_ampliada.md` usan bloques MyST `{code-cell}`, no un cuaderno Jupytext independiente del EDA).

---

## 2. Qué se encontró (evidencia y datos reales)

### Fuentes documentales y de código localizadas
- **Generador de figuras EDA del manuscrito:** `docs/paper_sm_cfhr/scripts/generate_eda_figures.py` (`9` figuras en `docs/paper_sm_cfhr/figures/eda_*.pdf`).
- **Sección científica del manuscrito y suplemento:** `docs/paper_sm_cfhr/sections/03_datos_eda.tex`, `docs/paper_sm_cfhr/suplemento.tex` (Sección S5) y `docs/paper_sm_cfhr/appendices/B_escenarios_benchmarks.tex` (Tabla S2).
- **Material complementario heredado:** `book/02_datos.md`, `book/figuras/eda_*.png` (`13` figuras PNG históricas) y `dashboard/pages/eda.py`.

### Datos reales verificados contra `data/manifests/data_manifest.json`
| Archivo | Filas | Columnas | Tamaño (B) | SHA-256 coincidente |
|---|---:|---:|---:|---|
| `base_generacion_clima/base_planta_dia.csv` | `12,756` | `24` | `3,451,644` | `True` |
| `datos_pronostico/pronostico_diario.csv` | `16,286` | `12` | `1,452,280` | `True` |
| `datos_pronostico_multihorizonte/pronostico_28d_gefs.csv` | `65,688` | `10` | `7,972,444` | `True` |

---

## 3. Reconciliación numérica sobre los datos reales

Se distinguió explícitamente entre recuentos documentados aguas arriba (previos a exportar `base_planta_dia.csv`) y recuentos calculados directamente desde los CSV reales:

- **Documentados aguas arriba (`03_datos_eda.tex` / `generate_eda_figures.py`):** `30,964` registros recurso–día en XM $\to$ `19,685` con capacidad neta y energía positiva $\to$ `13,651` con coordenadas verificadas y $\mathrm{FC} \le 1{,}05$ $\to$ `12,756` tras excluir `< 60` días post-arranque y exigir $\ge 100$ días por planta.
- **Calculados directamente en `base_planta_dia.csv`:**
  - `12,756` registros totales en `17` centrales y `7` grupos espaciales (`0` llaves duplicadas, `0` faltantes en `fc` y meteorología base).
  - Filtro de completitud `horas_xm > 6`: **`12,725` registros válidos** (`251`–`1,032` por planta) y **`31` registros incompletos excluidos** (`0.24%`).
  - Matiz verificado en los `31` registros `horas_xm <= 6`: su mediana de $\mathrm{FC}$ es `0.0126` (P75 `0.0321`), con `24/31` por debajo de `0.04` y `7` jornadas entre `0.046` y `0.1026` (precisando la síntesis textual `"todos con factor de capacidad < 0,04"` de `03_datos_eda.tex`).
  - Rendimiento específico ($\mathrm{FC} \times 24 / \mathrm{gti10}$): mediana `1.08`, **`39` episodios `< 0.3`** en la cohorte válida `> 6 h` (`68` en el panel completo; `70` registros anómalos combinados = `0.55%`) y `446` días con razón `> 1.5`.
  - Escala y ampliaciones: capacidades netas entre `9.8` y `388.0 MW` (`39.59x`) con **`7` ampliaciones discretas en `6` centrales** (`3HF5`, `3IZ6`, `EPFV`, `GYPO` $\times 2$, `MATA`, `TPUY`).
  - Dependencia y meteorología: Spearman intraplanta (`fc` vs `rad_bm`) entre `0.578` y `0.767` (mediana `0.692`) frente a `-0.097` entre medianas de planta; `best_match` supera a `ERA5` en `+0.182` kWh/m²/día (DE `0.675`, $r = 0.800$); `ACF(1)` del `FC` entre `0.160` y `0.640` (mediana `0.327`); correlación cruzada mediana `0.782` en los `20` pares intrazona ($<100\text{ km}$) frente a `0.306` en los `116` pares interzona ($\ge 123.98\text{ km}$).

---

## 4. Qué se reconstruyó e integró

1. **Parametrización y reconciliación de `docs/paper_sm_cfhr/scripts/generate_eda_figures.py`:**
   - Se separaron explícitamente los `3` conteos documentados aguas arriba (`UPSTREAM_DOCUMENTED_COUNTS`) de los conteos calculados dinámicamente desde `df` (`len(df)`, número de plantas, número de grupos, días válidos mínimos y máximos).
   - Se parametrizaron `out_dir`, `formats` y `close` conservando intactas las figuras vectoriales congeladas en `docs/paper_sm_cfhr/figures/eda_*.pdf`.
2. **Módulo reutilizable `src/sm_cfhr/eda.py`:**
   - Carga y verificación SHA-256 contra `data/manifests/data_manifest.json` (lanza `FileNotFoundError` explícito si falta `base_planta_dia.csv` sin fabricar datos sintéticos).
   - Esquema, auditoría de calidad y faltantes, reconciliación de cohorte, distancias Haversine por grupo, detección de ampliaciones, análisis de irradiación y degradación `GEFSv12`, autocorrelación, dependencia espacial, resúmenes meteorológicos y `2` figuras complementarias (`eda_capacidad_ampliaciones.png`, `eda_irradiacion_y_pronostico.png`).
3. **Generador y cuaderno reconstruido ejecutado:**
   - `scripts/eda/generar_notebook_eda.py` genera el cuaderno de `18` secciones identificado explícitamente como **Notebook reconstruido**.
   - `notebooks/actuales/01_analisis_exploratorio_datos.ipynb` ejecutado íntegramente sobre los datos reales (`5,134,908` bytes, `11` salidas PNG integradas, `0` errores).
   - `11` figuras reproducibles exportadas en `resultados/eda_reconstruido/figuras/*.png`.
4. **Integración en el Jupyter Book (`book/`):**
   - Capítulo sincronizado ejecutado en `book/02_analisis_exploratorio_datos.ipynb` integrado inmediatamente después de `02_datos.md` y antes de la metodología y evaluación (`03_benchmarks.md`, `05_modelo_original.md`, `06_validacion.md`).
   - Navegación actualizada en `book/myst.yml`, `book/_toc.yml` y `book/intro.md`, fijando `site.template` en `myst.yml` a `myst-to-react@1.4.1/book-theme.zip` compatible con `jupyter-book v2.1.6` (`myst 1.10.1`).
   - Se preservaron intactos todos los resultados congelados (`resultados/evaluacion_ashr_oof/`, `docs/paper_sm_cfhr/figures/`), los `2` cuadernos actuales existentes y los `6` cuadernos históricos.
5. **Pruebas automatizadas:** `tests/test_eda_reconstructed.py`.

---

## 5. Verificaciones ejecutadas

| Verificación | Comando / herramienta | Resultado observado |
|---|---|---|
| Compilación estricta Python | `python -W error::SyntaxWarning -W error::DeprecationWarning -m compileall -f -q src/sm_cfhr/eda.py scripts/eda/generar_notebook_eda.py docs/paper_sm_cfhr/scripts/generate_eda_figures.py tests/test_eda_reconstructed.py` | **PASS** (código `0`, `0` advertencias). |
| Ejecución completa del cuaderno EDA | `python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=solarpv-eda --inplace` en `notebooks/actuales/01_analisis_exploratorio_datos.ipynb` y `book/02_analisis_exploratorio_datos.ipynb` | **PASS** (`0` errores, `11/11` figuras PNG incrustadas y `14` celdas de código ejecutadas). |
| Pruebas automatizadas (`pytest`) | `pytest tests/test_eda_reconstructed.py tests/test_notebook_editorial_integrity.py tests/test_notebook_audit_fixes.py tests/test_adaptive_structured_huber.py tests/test_auditoria_inferencia_v2.py tests/test_revision_independiente_v2.py -v` (`solarpv-eda`) | **PASS** (`38 passed in 13.37s`). |
| Construcción de Jupyter Book | `cd book && jupyter-book build --html` (`jupyter-book v2.1.6` / `myst 1.10.1`) + `localizar_html.py` + `revisar_salidas.py` | **PASS** (`12` páginas HTML compiladas; `0` advertencias ni errores en `02_analisis_exploratorio_datos.ipynb`; `localizar_html: 17 archivos`; `revisar_salidas: 0 celdas con error`). |

> **Nota sobre capítulos heredados del libro (`book/`):** durante la construcción estática del libro completo, `02_datos.md` emite un aviso heredado por la directiva `include` de `../data/DATA_STATEMENT.md` (archivo ausente en `sm-cfhr`), y las celdas `{code-cell}` de los capítulos heredados del Entregable 2 (`02_datos.md`, `03_benchmarks.md`, `05_modelo_original.md`, `06_validacion.md`, `07_evaluacion_ampliada.md`, `08_dashboard.md`) leen salidas CSV de `resultados/pruebas_guia/`, `resultados/benchmark/` y `artifacts/` no versionadas en `sm-cfhr`. Dichos capítulos se mantuvieron sin reestructuración conforme al alcance establecido.
