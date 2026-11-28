# Índice Editorial y Mapa Documental — SM-CFHR

Este directorio (`docs/inventario_editorial/`) consolida el mapa documental del repositorio `sm-cfhr` para facilitar la limpieza editorial y científica posterior sin pérdida de trazabilidad.

## Archivos de este inventario

- [`INDEX.md`](INDEX.md): mapa general de documentos científicos, técnicos y públicos.
- [`ARCHIVOS_A_REVISAR.md`](ARCHIVOS_A_REVISAR.md): listado exhaustivo de archivos con texto susceptible de revisión editorial (`.tex`, `.md`, `.ipynb`, `.bib`, `.py`, `.lean`, generadores y figuras), separado en públicos (Niveles A y B) e internos/históricos (Nivel C).
- [`PROCEDENCIA.md`](PROCEDENCIA.md): trazabilidad de origen desde las cinco carpetas autorizadas.
- [`CONFLICTOS.md`](CONFLICTOS.md): versiones superadas, divergencias detectadas entre worktrees/carpetas y decisiones de conservación.
- [`MANIFEST.csv`](MANIFEST.csv): inventario completo con ruta, tamaño en bytes, hash SHA-256, categoría y procedencia de los 318 archivos versionados/integrados.

---

## Mapa por niveles documentales

### Nivel A — Publicación científica y artefactos públicos principales
- **Manuscrito principal:** [`docs/paper_sm_cfhr/main.tex`](../paper_sm_cfhr/main.tex) y [`docs/paper_sm_cfhr/main.pdf`](../paper_sm_cfhr/main.pdf)
- **Material suplementario:** [`docs/paper_sm_cfhr/suplemento.tex`](../paper_sm_cfhr/suplemento.tex) y [`docs/paper_sm_cfhr/suplemento.pdf`](../paper_sm_cfhr/suplemento.pdf)
- **Secciones y apéndices:** `docs/paper_sm_cfhr/sections/` (10 archivos `.tex`), `docs/paper_sm_cfhr/appendices/` (3 archivos `.tex`), `docs/paper_sm_cfhr/tables/` (4 tablas `.tex`)
- **Bibliografía LaTeX:** [`docs/paper_sm_cfhr/bibliography/bibliography.bib`](../paper_sm_cfhr/bibliography/bibliography.bib)
- **Figuras científicas:** `docs/paper_sm_cfhr/figures/` (14 figuras `.pdf`)
- **Notebook científico principal:** [`notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb`](../../notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb)
- **Formalización matemática en Lean 4:** `formal/sm_cfhr_lean/` (26 declaraciones en `SMCFHR/*.lean`, `THEOREMS_MANIFEST.json`, `MATRIZ_LATEX_LEAN.csv`)

### Nivel B — Documentación técnica, código y reproducibilidad
- **Raíz pública:** [`README.md`](../../README.md), [`PROVENANCE.md`](../../PROVENANCE.md), [`CITATION.cff`](../../CITATION.cff), [`LICENSE`](../../LICENSE), [`pyproject.toml`](../../pyproject.toml)
- **Código del estimador y pipeline:** `src/adaptive_structured_huber.py`, `src/sm_cfhr/`, `src/ashr_oof_pipeline/`
- **Generadores y scripts:** `scripts/evaluacion/generar_notebook_ashr.py`, `docs/paper_sm_cfhr/scripts/generate_conceptual_figures.py`, `docs/paper_sm_cfhr/scripts/integrate_results.py`
- **Pruebas unitarias:** `tests/`
- **Guías técnicas y datos:** [`docs/README.md`](../README.md), [`src/sm_cfhr/README.md`](../../src/sm_cfhr/README.md), [`notebooks/actuales/README_REPRODUCCION_ASHR.md`](../../notebooks/actuales/README_REPRODUCCION_ASHR.md), [`docs/reproducibilidad/CONDICIONES_COMPUTACIONALES_OOF.md`](../reproducibilidad/CONDICIONES_COMPUTACIONALES_OOF.md), `data/README.md`, `benchmarks/README.md`

### Nivel C — Auditorías internas, metodología, bibliografía e historial
- **Auditoría bibliográfica (integrada desde `bibliografia_sm_cfhr/`):** `docs/bibliografia/` (`AUDITORIA_BIBLIOGRAFICA.md` y 5 archivos `.csv` de trazabilidad)
- **Metodología transferible (integrada desde `extraccion_metodologia_sm_cfhr/`):** `docs/metodologia/` (`CATALOGO_MODELOS_CUSTOM.md`, `METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`)
- **Auditorías de cierre y preflight:** `docs/revisiones/`, `docs/auditoria_entregable3/`, `docs/auditoria_preflight_final/`, `docs/investigacion/`, `docs/paper_sm_cfhr/` (`AUDITORIA_*`, `INFORME_*`, `MATRIZ_*`, `PROPUESTA_*`)
- **Protocolo experimental y auxiliares:** `experiments/`, [`notebooks/actuales/auditoria_inferencia_estadistica.ipynb`](../../notebooks/actuales/auditoria_inferencia_estadistica.ipynb), `book/`, `dashboard/`
- **Campaña aislada en cuarentena:** `archive/experimentos_no_autorizados_cf_benchmarks/`
