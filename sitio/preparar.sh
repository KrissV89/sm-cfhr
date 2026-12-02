#!/usr/bin/env bash
# Copia los cuadernos ejecutados de notebooks/actuales/ a sitio/ antes de construir (no se versionan aquí)
# y adapta los enlaces internos del índice (#Título-con-tildes) a los los identificadores de Sphinx/MyST (minúsculas, sin puntuación).
# Los originales no se modifican.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for n in 01_analisis_exploratorio_datos 02_entrenamiento_y_protocolo_oof evaluacion_cientifica_ashr_oof auditoria_inferencia_estadistica; do
  cp "../notebooks/actuales/$n.ipynb" .
done
python3 - <<'PY'
import json, re, urllib.parse
def slug(s): return re.sub(r"\s+", "-", re.sub(r"[^\w\- ]", "", urllib.parse.unquote(s).lower())).strip("-")
TITULOS = {"01_analisis_exploratorio_datos": "Análisis exploratorio de datos",
           "02_entrenamiento_y_protocolo_oof": "Entrenamiento y protocolo experimental",
           "evaluacion_cientifica_ashr_oof": "Evaluación de los modelos",
           "auditoria_inferencia_estadistica": "Auditoría estadística"}
for n in TITULOS:
    nb = json.load(open(f"{n}.ipynb", encoding="utf-8"))
    # El menú lateral usa el primer encabezado: se acorta en la copia.
    c0 = nb["cells"][0]
    l = "".join(c0["source"]).split("\n", 1)
    c0["source"] = ("# " + TITULOS[n] + "\n" + (l[1] if len(l) > 1 else "")).splitlines(keepends=True)
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        t = "".join(c["source"])
        t2 = re.sub(r"\]\(#([^)\s]+)\)", lambda m: f"](#{slug(m.group(1))})", t)
        if t2 != t:
            c["source"] = t2.splitlines(keepends=True)
    json.dump(nb, open(f"{n}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
