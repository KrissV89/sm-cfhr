# Cierre editorial y publicación del Jupyter Book de SM-CFHR

## 1. Cambios del colaborador incorporados

Se partió de la rama `origin/feat/sitio-notebook-pages` (`f5d05e4`, derivada de `main` en `0dc16bf`), creada por `@BuggedSpaceman` (`YisusParker`), sobre la rama aislada `docs/cierre-editorial-sitio`. Se conservaron íntegros sus cuatro commits (`34d0ef3`, `4a2ff9a`, `09d377e`, `f5d05e4`):

- Sitio nuevo en `sitio/` con Jupyter Book 1 (`sphinx_book_theme`), separado del libro histórico `book/` (K1/W1).
- `sitio/preparar.sh`, `sitio/_config.yml` y `sitio/_toc.yml`.
- Capítulos `sitio/intro.md`, `sitio/01_modelo.md` y `sitio/05_limitaciones_reproducibilidad.md`.
- Correcciones editoriales en `notebooks/actuales/` (`01_analisis_exploratorio_datos.ipynb`, `evaluacion_cientifica_ashr_oof.ipynb`, `auditoria_inferencia_estadistica.ipynb`) sin alterar salidas guardadas.
- Workflow `.github/workflows/deploy-sitio.yml` y actualización inicial de `CITATION.cff`.

## 2. Conflictos resueltos

- No hubo conflictos de fusión con `main`, dado que `origin/feat/sitio-notebook-pages` ya partía del commit `HEAD` de `main` (`0dc16bf`).
- **Desincronización entre notebooks y generadores:** los cambios editoriales de `f5d05e4` se habían aplicado directamente sobre los `.ipynb` de `notebooks/actuales/`, dejando el texto anterior en sus generadores (`scripts/eda/generar_notebook_eda.py`, `scripts/evaluacion/generar_notebook_ashr.py`, `scripts/evaluacion/generar_notebook_auditoria_inferencia.py`). Se sincronizaron los tres generadores.
- **Regresión en prueba del EDA:** el cambio de `Notebook reconstruido` a `cuaderno reconstruido` en `01_analisis_exploratorio_datos.ipynb` hacía fallar `test_executed_eda_notebooks_and_editorial_integrity` en `tests/test_eda_reconstructed.py`. Se actualizó la aserción para aceptar ambas formas (`notebook reconstruido` o `cuaderno reconstruido`).

## 3. Archivos editados

- `CITATION.cff`: inclusión de `Jesús David Arévalo Montilla` junto a `Enmanuel David Diaz Molinares` con su afiliación institucional verificada en `docs/paper_sm_cfhr/main.tex`.
- `sitio/_config.yml`: actualización del campo `author` a ambos autores.
- `sitio/README.md`: corrección de «Jupyter Book 2» a «Jupyter Book 1 (`sphinx_book_theme`)».
- `sitio/intro.md`: incorporación explícita de la motivación (escala $39{,}6\times$, anomalías, degradación NWP) y guía de navegación del libro.
- `sitio/01_modelo.md`: definición explícita del factor de capacidad, grupos de variables de entrada, conversión a unidades físicas ($\text{kWh}$), estrategias de horizonte y limitaciones estructurales.
- `sitio/05_limitaciones_reproducibilidad.md`: detalle de las limitaciones del estudio (selección retrospectiva de `Mejor_Bib`, dependencia entre los 28 escenarios, niveles A y B de reproducción).
- `README.md`: enlace al Jupyter Book de SM-CFHR (`https://krissv89.github.io/sm-cfhr/` y `sitio/`), aclarando que `book/` conserva el material histórico de K1/W1.
- `scripts/eda/generar_notebook_eda.py`, `scripts/evaluacion/generar_notebook_ashr.py`, `scripts/evaluacion/generar_notebook_auditoria_inferencia.py`: sincronización con las correcciones editoriales de `f5d05e4`.
- `tests/test_eda_reconstructed.py`: aceptación de `cuaderno reconstruido` además de `notebook reconstruido`.

## 4. Cambios editoriales relevantes

- Se aplicaron los criterios de A17 y G-Editorial (AICHATBOTSPENDEJOS v1.16) manteniendo la terminología técnica legítima (pérdida de Huber, MAD, varianza HAC, factor de capacidad, inferencia retrospectiva, bootstrap estacionario).
- Se verificó la separación documental: `sitio/` expone únicamente SM-CFHR; `book/` y `dashboard/` quedan documentados como material histórico de K1/W1 (Nivel C en `docs/README.md`).
- **Dashboard definitivo** (`https://dashboard-sm-cfhr.vercel.app/`, repositorio aparte `BuggedSpaceman/dashboard-sm-cfhr`; el `dashboard/` de este repositorio es la aplicación Dash heredada de K1/W1). La tabla de 28 escenarios no mostraba p-valores. Se añadieron las columnas «p Holm vs Bib.» y «p Holm vs MM30» a partir de `resultados/evaluacion_ashr_oof/inferencia/tabla_inferencia.csv` (v2.0.0, ya calculada; idéntica a la copia de `inferencia_revision_independiente_v2/01_referencia_original`), unidas por (`escenario`, `referencia`) y sin recalcular nada. Las 28 claves y los 28 `Mejor_Bib` coinciden con los del dashboard.
  - Resultado por contraste (56 = 28 × 2): 7 significativos tras Holm, 17 no significativos, 4 nominales que no sobreviven a Holm y 28 **«No evaluado»** (`T_eff` < 30, sin contraste válido; el `p_holm = 1` del CSV en esos casos no se muestra).
  - Holm se aplica sobre los 56 contrastes de esa tabla; el «252» del dashboard corresponde a otra familia (todas las bibliotecas) y no se mezcló.
  - Cambio hecho en la rama local `feat/pvalores-escenarios` del repositorio del dashboard (`tools/build_data.py`, `js/app.js`, `index.html`, `data/fuente/39_*.csv`, JSON regenerado). **No se publicó**: es un repositorio ajeno y requiere push y revisión de su propietario. No se verificó visualmente en navegador (la extensión no estaba conectada); sí `node --check`, regeneración de datos y formato de celdas sobre los datos reales.

## 5. Pruebas ejecutadas

Comando ejecutado en `solarpv-eda` (`Python 3.11.15`):

```bash
python -m pytest tests/test_adaptive_structured_huber.py tests/test_selector_ashr_v2.py tests/test_bloqueadores_v1_1.py tests/test_notebook_editorial_integrity.py tests/test_notebook_audit_fixes.py tests/test_eda_reconstructed.py tests/test_auditoria_inferencia_v2.py -q
```

Resultado: **39 passed, 0 failed** (14 warnings de `pyparsing`/`matplotlib`). Incluye las pruebas del CI y las cuatro editoriales.

**CI (`SM-CFHR Verification`):** fallaba en `main` y en este PR por `ModuleNotFoundError: psutil` (usado en `src/sm_cfhr/persistence.py` y `parallel/`, no declarado). Tras declarar `psutil`, el CI mostró otra dependencia ausente (`xgboost`, usado por `scripts/evaluacion/produccion_multihorizonte.py` en `test_bloqueadores_v1_1.py`). Ambas se declararon en `pyproject.toml` (`xgboost` en el extra `dev`) y en los dos `requirements`. Con ambas, el CI llega a `test_bloqueadores_v1_1.py` y **sigue fallando** en `test_blocker_b_*` y `test_blocker_c_*`: leen archivos de datos (un ZIP) que no están en el repositorio público. Con los datos locales las 39 pruebas pasan. Queda pendiente decidir si el CI se limita a las pruebas que no requieren datos externos; el workflow de Pages es independiente y no depende de este CI.

## 6. Resultado de compilación del Jupyter Book

Ejecutado en `sitio/` con `bash preparar.sh && jupyter-book build .` usando `Jupyter Book 1.0.4.post1` y `Sphinx 7.4.7` (sin ejecutar notebooks; salidas previamente guardadas):

- Compilación exitosa (`build succeeded`), **0 errores y 0 advertencias**.
- Artefacto generado en `sitio/_build/html/index.html` con los 6 documentos (`intro`, `01_modelo`, `01_analisis_exploratorio_datos`, `evaluacion_cientifica_ashr_oof`, `auditoria_inferencia_estadistica`, `05_limitaciones_reproducibilidad`) y 30 figuras copiadas.

## 7. Estado del workflow y publicación

- **Workflow `.github/workflows/deploy-sitio.yml`:** validado estáticamente. Usa `actions/checkout@v4`, `actions/setup-python@v5`, `jupyter-book>=0.15,<2`, `bash preparar.sh`, `jupyter-book build .` y `actions/deploy-pages@v4`, con permisos mínimos (`contents: read`, `pages: write`, `id-token: write`) y sin secretos adicionales.
- **Estado de publicación:** el sitio **no está publicado aún** en `https://krissv89.github.io/sm-cfhr/`, porque el workflow se dispara al hacer push a `main` y la rama de trabajo aún requiere revisión y merge mediante Pull Request.

## 8. Acciones administrativas pendientes

1. Revisar y aprobar el Pull Request de `docs/cierre-editorial-sitio` hacia `main` (sin merge automático).
2. Decidir qué pruebas ejecuta el CI sin los datos externos (ver sección 5).
3. En GitHub: **Settings → Pages → Source: GitHub Actions** (requiere permisos de administrador del repositorio).
4. Verificar la primera ejecución del workflow *Desplegar sitio SM-CFHR en GitHub Pages* tras el merge y comprobar `https://krissv89.github.io/sm-cfhr/`.

## 9. Limitaciones que siguen abiertas

- Las 22 referencias comparadas operaron en energía bruta (`kWh`), sin aislar experimentalmente el efecto de la normalización por capacidad frente al del algoritmo.
- Cohorte única de 17 plantas fotovoltaicas colombianas ($G = 7$ zonas espaciales), sin conjuntos externos ni validación prospectiva independiente.
- Inferencia estadística (`v2.0.0`) y selección de `Mejor_Bib` de carácter retrospectivo sobre las predicciones OOF congeladas.
- Subcobertura conformal en $D+1$ ($83{,}24\%$ para un nominal de $90\%$).
- Datos brutos primarios (XM, Open-Meteo, NOAA GEFSv12) y 28 CSV de referencia excluidos del repositorio público por redistribución y tamaño (reproducción pública limitada al Nivel A).
