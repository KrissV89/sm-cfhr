#!/bin/bash
# Compila main.tex o suplemento.tex con el TinyTeX local del proyecto (sin latexmk).
# Uso (desde esta carpeta):  ./compilar.sh main      o      ./compilar.sh suplemento
# Requisitos: la instalacion local descrita en CAMBIOS.md (carpeta .tools/ en la raiz del repo).
set -e
source "$HOME/.local/share/smcfhr-tools/env.sh"
N=${1:-main}
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error "$N.tex" >/dev/null 2>&1 || { echo "FALLO pdflatex"; grep -n "^!" -A3 "$N.log" | head -20; exit 1; }
bibtex "$N" >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode "$N.tex" >/dev/null 2>&1
pdflatex -interaction=nonstopmode "$N.tex" >/dev/null 2>&1
echo "== $N: $(pdfinfo "$N.pdf" | grep Pages)"
echo "-- errores LaTeX: $(grep -c '^!' "$N.log" || true)"
echo "-- referencias/citas sin resolver:"; grep -i "undefined" "$N.log" | sort -u | head
echo "-- '??' en el PDF: $(pdftotext "$N.pdf" - | grep -c '??' || true)"
echo "-- marcas [REVISAR] pendientes:"; pdftotext "$N.pdf" - | grep -c "REVISAR" || true
