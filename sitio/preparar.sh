#!/usr/bin/env bash
# Copia los cuadernos ejecutados de notebooks/actuales/ a sitio/ antes de construir (no se versionan aquí)
# y adapta los enlaces internos del índice (#Título-con-tildes) a los identificadores de MyST (#t-tulo-...).
# Los originales no se modifican.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for n in 01_analisis_exploratorio_datos evaluacion_cientifica_ashr_oof auditoria_inferencia_estadistica; do
  cp "../notebooks/actuales/$n.ipynb" .
done
python3 - <<'PY'
import json, re, urllib.parse
def slug(s): return re.sub(r"[^a-z0-9]+", "-", urllib.parse.unquote(s).lower()).strip("-")
for n in ["01_analisis_exploratorio_datos", "evaluacion_cientifica_ashr_oof", "auditoria_inferencia_estadistica"]:
    nb = json.load(open(f"{n}.ipynb", encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        t = "".join(c["source"])
        t2 = re.sub(r"\]\(#([^)\s]+)\)", lambda m: f"](#{slug(m.group(1))})", t)
        if t2 != t:
            c["source"] = t2.splitlines(keepends=True)
    json.dump(nb, open(f"{n}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
