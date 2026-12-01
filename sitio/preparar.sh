#!/usr/bin/env bash
# Copia los cuadernos ejecutados de notebooks/actuales/ a sitio/ antes de construir (no se versionan aquí).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for n in 01_analisis_exploratorio_datos evaluacion_cientifica_ashr_oof auditoria_inferencia_estadistica; do
  cp "../notebooks/actuales/$n.ipynb" .
done
