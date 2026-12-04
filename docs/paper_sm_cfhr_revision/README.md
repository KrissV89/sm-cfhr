> **Aviso:** esta carpeta es una copia de trabajo de `docs/paper_sm_cfhr/` con la revisión según la guía del profesor. El resto de este README es el del paper oficial (26 páginas) y no refleja estos cambios (30 páginas). Empieza por [`LEEME.md`](LEEME.md).

# Manuscrito científico SM-CFHR (`docs/paper_sm_cfhr/`)

Fuentes LaTeX, figuras vectoriales PDF y tablas del manuscrito principal (`main.tex` $\to$ `main.pdf`, 26 páginas) y del material suplementario (`suplemento.tex` $\to$ `suplemento.pdf`, 11 páginas).

## Compilación (requiere `pdflatex` y `bibtex`, p. ej. TeX Live 2026)

### Manuscrito principal
```bash
cd docs/paper_sm_cfhr
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
# O con latexmk:
latexmk -pdf -interaction=nonstopmode main.tex
```

### Material suplementario
```bash
cd docs/paper_sm_cfhr
pdflatex -interaction=nonstopmode suplemento.tex
bibtex suplemento
pdflatex -interaction=nonstopmode suplemento.tex
pdflatex -interaction=nonstopmode suplemento.tex
# O con latexmk:
latexmk -pdf -interaction=nonstopmode suplemento.tex
```

## Archivos de `appendices/`
- `appendices/B_escenarios_benchmarks.tex`: se compila con `\input` dentro de `suplemento.tex` (Tablas S2–S5).
- `appendices/A_demostraciones.tex` y `appendices/C_verificacion_lean4.tex`: borradores históricos que no se compilan; su contenido vigente está en las secciones S1 y S2 de `suplemento.tex`.

## Regenerar las figuras desde el OOF congelado (sin reentrenar)
```bash
python docs/paper_sm_cfhr/scripts/generate_oof_figures.py
```
