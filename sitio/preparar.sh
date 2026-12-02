#!/usr/bin/env bash
# Copia los cuadernos ejecutados a sitio/ antes de construir (las copias no se versionan) y, solo en la copia:
#  - acorta el título del primer encabezado, que es el que usa el menú lateral;
#  - adapta los enlaces internos del índice (#Título-con-tildes) a los identificadores de Sphinx/MyST;
#  - convierte los enlaces relativos a documentos del repo (a GitHub, o a texto si el archivo no existe);
#  - oculta rutas locales de Windows que aparecen en las salidas guardadas.
# Los cuadernos originales no se modifican.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 - <<'PY'
import json, os, re, urllib.parse
def slug(s): return re.sub(r"\s+", "-", re.sub(r"[^\w\- ]", "", urllib.parse.unquote(s).lower())).strip("-")
# (carpeta de origen, nombre, título en el menú)
CUADERNOS = [
    ("actuales", "01_analisis_exploratorio_datos", "Análisis exploratorio de datos"),
    ("actuales", "02_entrenamiento_y_protocolo_oof", "Entrenamiento y protocolo experimental"),
    ("actuales", "evaluacion_cientifica_ashr_oof", "Evaluación de los modelos"),
    ("experimentos", "37_benchmark_espaciotemporal_con_meteorologia", "Benchmark D+1: espaciotemporal con clima"),
    ("experimentos", "38_benchmark_espaciotemporal_sin_meteorologia", "Benchmark D+1: espaciotemporal sin clima"),
    ("experimentos", "39_benchmark_intraplanta_con_meteorologia", "Benchmark D+1: intraplanta con clima"),
    ("experimentos", "40_benchmark_intraplanta_sin_meteorologia", "Benchmark D+1: intraplanta sin clima"),
    ("experimentos", "41_analisis_consolidado_benchmark_produccion", "Análisis consolidado del benchmark"),
    ("experimentos", "42_comparacion_ganadores_significancia", "Comparación de ganadores y significancia"),
    ("actuales", "auditoria_inferencia_estadistica", "Auditoría estadística"),
]
REPO = "https://github.com/KrissV89/sm-cfhr/blob/main"
RUTA = re.compile(r"C:\\Users\\Enma(\\Desktop\\FUUUN =\)\\invML)?", re.I)
def limpiar(x):
    if isinstance(x, str): return RUTA.sub(lambda m: "<raíz del proyecto>" if m.group(1) else "<usuario>", x)
    if isinstance(x, list): return [limpiar(i) for i in x]
    if isinstance(x, dict): return {k: limpiar(v) for k, v in x.items()}
    return x
for carpeta, n, titulo in CUADERNOS:
    nb = json.load(open(f"../notebooks/{carpeta}/{n}.ipynb", encoding="utf-8"))
    nb = limpiar(nb)
    c0 = nb["cells"][0]
    l = "".join(c0["source"]).split("\n", 1)
    c0["source"] = ("# " + titulo + "\n" + (l[1] if len(l) > 1 else "")).splitlines(keepends=True)
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        t = "".join(c["source"])
        t2 = re.sub(r"\]\(#([^)\s]+)\)", lambda m: f"](#{slug(m.group(1))})", t)
        # enlaces relativos a documentos del repo: se apuntan a GitHub si el archivo existe; si no, queda solo el texto
        def enlace(m):
            return f"[{m.group(1)}]({REPO}/{m.group(2)})" if os.path.exists(f"../{m.group(2)}") else m.group(1)
        t2 = re.sub(r"\[([^\]]+)\]\((?:\.\./)+((?:docs|scripts|src|resultados)/[^)\s]+)\)", enlace, t2)
        if t2 != t:
            c["source"] = t2.splitlines(keepends=True)
    json.dump(nb, open(f"{n}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
