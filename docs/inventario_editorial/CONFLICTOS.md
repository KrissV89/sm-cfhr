# Conflictos y Decisiones de Consolidación — SM-CFHR

Este documento registra las divergencias detectadas entre las cinco carpetas autorizadas y el criterio aplicado para resolverlas sin perder información ni sobrescribir trabajo vigente.

## 1. `sm-cfhr/` vs. `sm-cfhr-lean4-worktree/` (`formal/sm-cfhr-lean4`, `dfc4fb2`)

- **Diferencias detectadas:** 35 archivos compartidos presentan distinto hash SHA-256; 0 archivos existen exclusivamente en `sm-cfhr-lean4-worktree/`.
- **Causa:** `sm-cfhr-lean4-worktree/` refleja el estado `v1.0.x` del 2026-11-23, mientras que `sm-cfhr/` (`b8f121c`, 2026-11-27) incorpora `v3.0.0` y el cierre de auditoría `F01-F22`.
- **Detalle en `formal/sm_cfhr_lean/`:** Todos los archivos `.lean`, `THEOREMS_MANIFEST.json`, `lakefile.toml`, `lake-manifest.json` y `lean-toolchain` son idénticos en contenido hash entre ambos, salvo `formal/sm_cfhr_lean/README.md` (1362 B en `sm-cfhr/` frente a 1262 B en el worktree), donde `sm-cfhr/` precisa la versión exacta de Lean 4 (`v4.36.0`) y la revisión de Mathlib.
- **Decisión:** Se conserva íntegramente la versión de `sm-cfhr/`.

## 2. `sm-cfhr/` vs. `sm-cfhr-paper-worktree/` (`paper/sm-cfhr-methodology`, `615a5af` + `docs/paper_sm_cfhr/` sin trackear)

- **Diferencias detectadas:** 66 archivos compartidos con distinto hash y 23 archivos presentes únicamente en `sm-cfhr-paper-worktree/` (todos sin trackear dentro de `docs/paper_sm_cfhr/`).
- **Desglose de los 23 archivos exclusivos del worktree:**
  - 12 artefactos de compilación LaTeX (`bibtex.log`, `compile1-3.log`, `main.aux`, `main.bbl`, `main.blg`, `main.log`, `main.out`, `pdflatex1-3.log`), ignorados en `sm-cfhr/.gitignore`.
  - 11 archivos fuente `.tex` previos a la compactación editorial del commit `862da0c` (*compactación editorial del manuscrito 38→27 pp. y suplemento sincronizado*):
    - `sections/03_formulacion_problema.tex`, `04_modelo_sm_cfhr.tex`, `05_propiedades_matematicas.tex`, `06_datos_protocolo.tex`, `07_inferencia_estudios.tex`, `10_conclusiones.tex`, `11_reproducibilidad.tex`
    - `appendices/C_correspondencia_codigo.tex`, `D_eda_complementario.tex`, `E_verificacion_lean4.tex`
    - `tables/tab_res_veredicto_r3.tex`
- **Causa:** En `sm-cfhr/` el manuscrito fue reestructurado en 10 secciones (`01`–`10`) y 3 apéndices (`A`–`C`) más `suplemento.tex`, y actualizado tras el cierre `F01-F22`.
- **Decisión:** Se conserva íntegramente `sm-cfhr/docs/paper_sm_cfhr/`. Los borradores antiguos permanecen intactos en `sm-cfhr-paper-worktree/` (sin borrar ni modificar el worktree) por si el colaborador editorial necesitara consultar texto previo a la compactación.

## 3. `sm-cfhr/docs/paper_sm_cfhr/bibliography/bibliography.bib` vs. `bibliografia_sm_cfhr/bibliography.bib`

- **Diferencias detectadas:** `sm-cfhr/` tiene `24,927 B` frente a `24,154 B` en `bibliografia_sm_cfhr/` (y en `sm-cfhr-paper-worktree/`). El archivo de `sm-cfhr/` añade entradas como `hampel1986robust` y depura entradas retiradas durante la auditoría editorial.
- **Decisión:** Se conserva `docs/paper_sm_cfhr/bibliography/bibliography.bib` de `sm-cfhr/` como fuente vigente para compilación LaTeX y no se duplica la versión antigua en `docs/bibliografia/`.

## 4. PDFs privados en `bibliografia_sm_cfhr/papers/`

- **Situación:** `bibliografia_sm_cfhr/papers/` contiene 162 archivos PDF (810.08 MB).
- **Restricción:** Según `AUDITORIA_BIBLIOGRAFICA.md` (Regla R1, punto 3), los PDFs privados con copyright deben permanecer exclusivamente en `bibliografia_sm_cfhr/papers/` fuera del repositorio público.
- **Decisión:** Se integraron únicamente los 6 archivos de metadatos y auditoría bibliográfica (`AUDITORIA_BIBLIOGRAFICA.md` y 5 `.csv`) en `docs/bibliografia/`, dejando los 162 PDFs fuera de `sm-cfhr/`.
