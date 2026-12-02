"""Generator for the reconstructed Exploratory Data Analysis (EDA) notebook of SM-CFHR.

Reconstructs `notebooks/actuales/01_analisis_exploratorio_datos.ipynb` (and its synchronized
Jupyter Book chapter `book/02_analisis_exploratorio_datos.ipynb`) from:
1. `docs/paper_sm_cfhr/scripts/generate_eda_figures.py`
2. `docs/paper_sm_cfhr/sections/03_datos_eda.tex` and `suplemento.tex` (Section S5 / Table S2)
3. Real project datasets (`base_generacion_clima/base_planta_dia.csv`,
   `datos_pronostico/pronostico_diario.csv`,
   `datos_pronostico_multihorizonte/pronostico_28d_gefs.csv`)
4. Reusable analytical helpers in `src/sm_cfhr/eda.py`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


def build_eda_notebook(out_paths: list[Path]) -> list[Path]:
    """Build the unexecuted v4 EDA notebook and write it to each requested path."""
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python (solarpv-eda)", "language": "python", "name": "solarpv-eda"},
        "language_info": {"name": "python", "version": "3.11.15"},
    }
    cells: list[nbf.NotebookNode] = []
    counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"smcfhr-eda-{prefix}-{counter:02d}"

    def md(text: str) -> None:
        cell = nbf.v4.new_markdown_cell(text.strip() + "\n")
        cell["id"] = _next_id("md")
        cells.append(cell)

    def code(src: str) -> None:
        cell = nbf.v4.new_code_cell(src.strip() + "\n")
        cell["id"] = _next_id("code")
        cells.append(cell)

    # Portada y nota de procedencia
    md(r"""# Análisis exploratorio de datos (EDA): cohorte fotovoltaica de SM-CFHR (cuaderno reconstruido)

> **Nota de procedencia y reconstrucción:** El cuaderno exploratorio histórico original de la fase inicial del proyecto (referido como *cuaderno 02* en el mapa documental heredado) no existe como archivo `.ipynb` independiente en las carpetas del proyecto. Este cuaderno es una **reconstrucción científica reproducible** elaborada a partir de `docs/paper_sm_cfhr/scripts/generate_eda_figures.py`, `docs/paper_sm_cfhr/sections/03_datos_eda.tex`, el material suplementario (`suplemento.tex`, Sección S5 y Tabla S2) y los conjuntos de datos reales versionados localmente. Cada cifra calculada aquí proviene directamente de los archivos reales; los conteos previos a la exportación de `base_planta_dia.csv` que no residen en disco se identifican explícitamente como *documentados aguas arriba*.

## Estructura del análisis
1. Objetivos del análisis exploratorio
2. Descripción y procedencia de las fuentes
3. Carga y verificación de datos
4. Estructura del conjunto de datos
5. Valores faltantes y calidad
6. Depuración de la cohorte
7. Distribución geográfica de las 17 plantas y siete grupos
8. Cobertura temporal por planta
9. Distribución del factor de capacidad
10. Efecto de capacidad instalada y ampliaciones
11. Días incompletos y valores anómalos
12. Relación con irradiación
13. Estacionalidad
14. Autocorrelación temporal
15. Dependencia espacial entre plantas
16. Distribuciones de variables meteorológicas
17. Hallazgos relevantes para construir SM-CFHR
18. Limitaciones del EDA""")

    # 1. Objetivos
    md(r"""## 1. Objetivos del análisis exploratorio

Este análisis caracteriza el panel operativo fotovoltaico antes de formular o ajustar `SM-CFHR`. Persigue cinco objetivos técnicos:

1. **Verificar integridad y trazabilidad de los datos reales:** comprobar hashes criptográficos SHA-256, esquema de columnas, unidades físicas, duplicados y cobertura calendario.
2. **Auditar el protocolo de depuración y la completitud horaria:** reconciliar los filtros físicos de inclusión, el descarte de jornadas incompletas ($\le 6\text{ h}$ reportadas) y los episodios de bajo rendimiento específico.
3. **Cuantificar heterogeneidad de escala y cambios estructurales:** medir el rango de capacidades efectivas netas ($\text{MW}$), las ampliaciones discretas de potencia y las diferencias de nivel del factor de capacidad ($\mathrm{FC}$) entre centrales.
4. **Evaluar la señal meteorológica y los pronósticos NWP:** contrastar la asociación entre irradiación y $\mathrm{FC}$ dentro de cada planta frente a la variación entre plantas, comparar `best_match` frente a `ERA5` y medir la degradación de `NOAA GEFSv12` entre $1$ y $28$ días.
5. **Medir dependencia temporal y espacial:** estimar funciones de autocorrelación por planta y correlaciones cruzadas por distancia geográfica para fundamentar las particiones causales y la inferencia estadística.""")

    # 2. Procedencia
    md(r"""## 2. Descripción y procedencia de las fuentes

El estudio es observacional retrospectivo sobre la ventana del **1 de enero de 2024 al 31 de octubre de 2026** ($1\,035$ días calendario; instantánea descargada el 15 de noviembre de 2026) e integra cuatro fuentes primarias (XM S.A. E.S.P., 2026; Global Energy Monitor, 2026; Open-Meteo, 2026a, 2026b):

| Fuente primaria | Archivo derivado en el repositorio | Variables y resolución | Regla de no anticipación / licencia |
|---|---|---|---|
| **XM (operador del mercado eléctrico colombiano)** | `base_generacion_clima/base_planta_dia.csv` | Generación horaria sumada a escala diaria (`kwh`, $\text{kWh/día}$), horas con generación (`horas_xm`) y capacidad efectiva neta diaria (`cap_MW`, $\text{MW}$). | Clasificación `C` (transferencia privada autorizada bajo términos de XM). |
| **Global Solar Power Tracker (GEM)** | `base_generacion_clima/base_planta_dia.csv` | Coordenadas geográficas verificadas (`lat`, `lon` en WGS84) de las $17$ centrales solares. | Verificación de emplazamiento y agrupamiento espacial ($<100\text{ km}$). |
| **Open-Meteo (`best_match`, `ERA5`, `Previous Runs`)** | `base_generacion_clima/base_planta_dia.csv` y `datos_pronostico/pronostico_diario.csv` | Variables diarias realizadas/reanálisis y pronósticos emitidos $24\text{ h}$ antes de la validez (promedio ECMWF IFS $0{,}25^\circ$, GFS e ICON). | CC BY 4.0. Se descartó la *Historical Forecast API* porque empalma horas iniciales con $r=0{,}976$ frente al reanálisis (frente a $r=0{,}615$ en *Previous Runs*). |
| **NOAA GEFSv12 (corridas `00 UTC`)** | `datos_pronostico_multihorizonte/pronostico_28d_gefs.csv` | Pronósticos subestacionales diarios hasta $28$ días / $696\text{ h}$ (`lead_dias` $1$–$28$, $65\,688$ filas). | Clasificación `C` (panel procesado multihorizonte); emisión previa al origen `fecha_emision`. |

El objetivo adimensional diario se define como:

$$\mathrm{FC}_{i,t} = \frac{E_{i,t}}{24\,000\,C_{i,t}},$$

donde $E_{i,t}$ es la energía diaria generada ($\text{kWh/día}$) y $C_{i,t}$ es la capacidad efectiva neta vigente ($\text{MW}$; $1\text{ MW} \times 24\text{ h} = 24\,000\text{ kWh/día}$).""")

    # 3. Carga y verificación
    md(r"""## 3. Carga y verificación de datos

Se cargan los conjuntos reales desde las rutas declaradas en `data/manifests/data_manifest.json`, verificando tamaño en bytes y resumen criptográfico SHA-256 sin recurrir a datos sintéticos. Se reutilizan las funciones de `src/sm_cfhr/eda.py` y el generador `docs/paper_sm_cfhr/scripts/generate_eda_figures.py`.""")

    code(r"""import sys
import warnings
from pathlib import Path
from IPython.display import Image, Markdown, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="IProgress not found")

_CUR = Path.cwd().resolve()
ROOT = next(p for p in (_CUR, *_CUR.parents) if (p / "data" / "manifests" / "data_manifest.json").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sm_cfhr import eda as eda_mod

eda_figs = eda_mod.load_eda_figure_generator(ROOT)
FIG_OUT_DIR = ROOT / "resultados" / "eda_reconstruido" / "figuras"
FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)

df_base, df_pron, df_gefs, verif_df = eda_mod.load_and_verify_datasets(ROOT)
display(verif_df)
assert verif_df["sha256_coincide"].all(), "Discrepancia SHA-256 respecto a data_manifest.json"
print(
    f"Rango base_planta_dia.csv: {df_base['date'].min().strftime('%Y-%m-%d')} a "
    f"{df_base['date'].max().strftime('%Y-%m-%d')} | filas={len(df_base):,} | "
    f"plantas={df_base['code'].nunique()} | grupos={df_base['grupo'].nunique()}"
)""")

    # 4. Estructura
    md(r"""## 4. Estructura del conjunto de datos

La tabla principal `base_planta_dia.csv` contiene `24` columnas de identificación espacial, generación observada, capacidad neta diaria, variables meteorológicas modeladas y variables auxiliares. A continuación se listan el esquema de columnas con unidades y el inventario completo de las `17` centrales.""")

    code(r"""schema_df = eda_mod.build_schema_summary(df_base)
display(schema_df)

plant_tbl, group_tbl, shared_pairs = eda_mod.build_plant_and_group_tables(df_base, eda_figs._haversine_km)
display(plant_tbl)""")

    # 5. Valores faltantes y calidad
    md(r"""## 5. Valores faltantes y calidad

Antes de analizar distribuciones, se comprueba la unicidad de llaves (`code`, `date` en el panel diario; `code`, `fecha_emision`, `fecha_objetivo`, `lead_dias` en `GEFSv12`), la ausencia de valores faltantes en la variable objetivo y los predictores meteorológicos, el cumplimiento de las cotas físicas básicas y la continuidad calendario por planta.""")

    code(r"""checks_df, gap_df = eda_mod.build_missing_and_gap_audit(df_base, df_pron, df_gefs)
display(checks_df)
display(gap_df)

display(Markdown(
    f"- **Llaves duplicadas:** `{int(checks_df['duplicados_clave'].sum())}` en los tres archivos.\n"
    f"- **Faltantes en objetivo y meteorología base:** `{int(checks_df.loc[0, 'nulos_objetivo_fc'])}` en `fc` y "
    f"`{int(checks_df.loc[0, 'nulos_meteo_base'])}` en las 7 variables meteorológicas base.\n"
    f"- **Faltantes en `fc_ayer`:** `{int(checks_df.loc[0, 'nulos_fc_ayer'])}` filas (primer día observado de planta o día posterior a un hueco en XM).\n"
    f"- **Retención calendario por planta (días válidos >6 h):** entre `{gap_df['retencion_valida_pct'].min():.2f}%` y "
    f"`{gap_df['retencion_valida_pct'].max():.2f}%` dentro de la ventana activa de cada planta."
))""")

    # 6. Depuración de la cohorte
    md(r"""## 6. Depuración de la cohorte

El protocolo de depuración (NIST/SEMATECH, 2003; Pipino et al., 2002; Jensen et al., 2024) distingue dos tramos de trazabilidad:

- **Recuentos documentados aguas arriba** (extracción cruda de XM documentada en `03_datos_eda.tex`, previa a guardar `base_planta_dia.csv`): de `30,964` registros recurso–día iniciales en XM, `11,279` carecen de capacidad efectiva neta registrada (`19,685` restantes), `6,034` corresponden a `33` recursos sin coordenadas verificadas (`13,651` restantes) y `895` caen en los primeros `60` días post-arranque (`12,756` restantes). Como el volcado bruto previo no se redistribuye en el repositorio, esas tres cifras iniciales se muestran explícitamente como documentadas.
- **Recuentos calculados directamente sobre los datos reales:** sobre `base_planta_dia.csv` se verifican `12,756` filas en `17` centrales y `7` grupos, y el filtro final de completitud operativa (`horas_xm > 6`) excluye `31` jornadas incompletas (`0.24%`) para consolidar `12,725` registros válidos.""")

    code(r"""reconcil_df = eda_mod.build_cohort_reconciliation(
    df_base,
    eda_figs.UPSTREAM_DOCUMENTED_COUNTS,
    pron_df=df_pron,
)
display(reconcil_df)

eda_figs.make_cohorte_y_mapa(df_base, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_flujo_cohorte.png")))""")

    md(r"""**Lectura:** Todas las filas de `base_planta_dia.csv` satisfacen `cap_MW > 0`, `kwh > 0`, `0 < fc <= 1.05`, `dias_desde_arranque >= 60` y `>= 100` días por planta (`12,756` verificados). El filtro final `horas_xm > 6` retiene `12,725` días–planta y descarta `31` jornadas con cobertura horaria insuficiente.""")

    # 7. Distribución geográfica
    md(r"""## 7. Distribución geográfica de las 17 plantas y siete grupos

Las `17` centrales se distribuyen en `7` conglomerados espaciales construidos mediante enlace simple con umbral de `100 km`. La tabla resume el tamaño de cada zona, su participación en el panel, su capacidad instalada agregada y las distancias intra e intergrupo calculadas mediante fórmula de Haversine.""")

    code(r"""display(group_tbl)
display(Markdown(
    f"**Celdas meteorológicas compartidas:** Se detectan `{len(shared_pairs)}` pares de plantas con series diarias "
    f"`rad_bm` idénticas (`{shared_pairs}`), por lo que las `17` centrales corresponden a `15` celdas meteorológicas distintas "
    "(a distancias de celda documentadas entre `2.0` y `5.7 km` respecto de cada planta)."
))

display(Image(filename=str(FIG_OUT_DIR / "eda_mapa_plantas.png")))""")

    md(r"""**Lectura:** La distribución espacial es desbalanceada: el Grupo 6 (región Caribe) concentra `6` plantas y el `30.89%` de los registros del panel (`3,940` filas), mientras el Grupo 7 (`5F43`, Alma II) contiene `1` sola planta y el `1.98%` (`253` filas). Dentro de cada grupo la distancia máxima es `51.28 km` (Grupo 4) y `49.14 km` (Grupo 6), mientras la separación mínima entre grupos distintos es `123.98 km`, respaldando el esquema *leave-one-group-out*.""")

    # 8. Cobertura temporal
    md(r"""## 8. Cobertura temporal por planta

Las centrales ingresan de forma escalonada entre enero de 2024 (`3EDL` y `3EFY`) y febrero de 2026 (`5F43`). A continuación se grafica la cobertura diaria válida (`horas_xm > 6`) de cada central.""")

    code(r"""df_v = df_base[df_base["horas_xm"] > 6].copy()
eda_figs.make_cobertura_y_horas(df_base, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_cobertura_temporal.png")))""")

    md(r"""**Lectura:** El número de días válidos (`horas_xm > 6`) oscila entre `251` días (`5F43`) y `1,032` días (`3EDL` y `3EFY`), frente a `253`–`1,034` días totales en `base_planta_dia.csv`. Esta asimetría de longitud entre series exige promediar métricas por planta ($\mathrm{MAE}_{\mathrm{macro}}$) para evitar que las plantas más antiguas dominen las evaluaciones globales.""")

    # 9. Distribución del factor de capacidad
    md(r"""## 9. Distribución del factor de capacidad

Sobre la cohorte válida (`horas_xm > 6`, `n = 12,725`), se calculan los estadísticos descriptivos globales y por planta del factor de capacidad diario.""")

    code(r"""fc_v = df_v["fc"]
q05, q25, q50, q75, q95 = fc_v.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
fc_stats = pd.DataFrame([
    {
        "cohorte": "Válida (>6 h)",
        "n": int(len(fc_v)),
        "media": round(float(fc_v.mean()), 4),
        "desv_est": round(float(fc_v.std()), 4),
        "min": round(float(fc_v.min()), 4),
        "p05": round(float(q05), 4),
        "q25": round(float(q25), 4),
        "mediana": round(float(q50), 4),
        "q75": round(float(q75), 4),
        "p95": round(float(q95), 4),
        "max": round(float(fc_v.max()), 4),
        "asimetria": round(float(fc_v.skew()), 3),
    },
    {
        "cohorte": "Completa panel (sin filtro >6 h)",
        "n": int(len(df_base)),
        "media": round(float(df_base["fc"].mean()), 4),
        "desv_est": round(float(df_base["fc"].std()), 4),
        "min": round(float(df_base["fc"].min()), 4),
        "p05": round(float(df_base["fc"].quantile(0.05)), 4),
        "q25": round(float(df_base["fc"].quantile(0.25)), 4),
        "mediana": round(float(df_base["fc"].median()), 4),
        "q75": round(float(df_base["fc"].quantile(0.75)), 4),
        "p95": round(float(df_base["fc"].quantile(0.95)), 4),
        "max": round(float(df_base["fc"].max()), 4),
        "asimetria": round(float(df_base["fc"].skew()), 3),
    },
])
display(fc_stats)

eda_figs.make_distribucion_y_rendimiento(df_base, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_distribucion_fc.png")))""")

    md(r"""**Lectura:** El $\mathrm{FC}$ diario en la cohorte filtrada presenta media `0.2481`, mediana `0.2500`, rango intercuartílico `0.2034`–`0.2954`, máximo `0.4360` y asimetría negativa (`-0.251` en la cohorte válida y `-0.310` en el panel completo), reflejando una cola izquierda extendida hacia valores bajos. Entre plantas, las medianas varían ampliamente desde `0.1930` (`3IQA`, Sunnorte) hasta `0.3066` (`EPFV`, El Paso), una amplitud (`0.114`) superior al error típico de pronóstico diario.""")

    # 10. Capacidad instalada y ampliaciones
    md(r"""## 10. Efecto de capacidad instalada y ampliaciones

La flota abarca casi dos órdenes de magnitud en tamaño eléctrico y registra ampliaciones discretas de capacidad efectiva neta durante la operación observada.""")

    code(r"""steps_df = eda_mod.detect_capacity_steps(df_base)
cap_min_pl = float(df_base["cap_MW"].min())
cap_max_pl = float(df_base["cap_MW"].max())
display(Markdown(
    f"- **Rango de capacidad efectiva neta:** `{cap_min_pl:.1f} MW` (`5F43`) a `{cap_max_pl:.1f} MW` (`GYPO`), "
    f"un cociente de escala de **`{cap_max_pl / cap_min_pl:.2f}x`**.\n"
    f"- **Ampliaciones discretas detectadas:** `{len(steps_df)}` escalones positivos en `{steps_df['code'].nunique()}` plantas."
))
display(steps_df)

fig_cap = eda_mod.plot_capacity_steps_and_scale(df_base, steps_df, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_capacidad_ampliaciones.png")))""")

    md(r"""**Lectura:** En unidades brutas (`kWh/día`), la energía mediana diaria escala directamente con la capacidad instalada (`39.6x` entre `5F43` y `GYPO`), de modo que cualquier pérdida en `kWh` queda dominada por las centrales mayores. Además, las `7` ampliaciones ocurren en escalones puntuales de hasta `+20.5%` (`TPUY`: `83` a `100 MW`; `3HF5`: `90` a `100 MW`), por lo que la normalización causal debe fijarse con la capacidad vigente al origen $C_{i,t}$ sin utilizar valores futuros.""")

    # 11. Días incompletos y valores anómalos
    md(r"""## 11. Días incompletos y valores anómalos

Se evalúa la completitud horaria (`horas_xm`) y la plausibilidad física mediante el rendimiento específico diario:

$$\mathrm{SY}_{i,t} = \frac{\mathrm{FC}_{i,t} \times 24}{\mathrm{GTI}_{10^\circ, i, t}} \quad \left[\frac{\text{h}}{\text{kWh/m}^2}\right],$$

contrastando los umbrales $\mathrm{horas\_xm} \le 6$ y $\mathrm{SY}_{i,t} < 0{,}3$.""")

    code(r"""anom_sum, anom_plant = eda_mod.audit_incomplete_and_anomalies(df_base)
display(pd.DataFrame([anom_sum]))
display(anom_plant)

display(Markdown(
    f"**Reconciliación puntual de registros incompletos (`horas_xm <= 6`):** se excluyen `{anom_sum['n_incompletos_le6h']}` filas "
    f"(`{anom_sum['pct_incompletos']:.2f}%`). Su mediana de FC es `{anom_sum['incompletos_fc_mediana']:.3f}` (P75 `{anom_sum['incompletos_fc_p75']:.3f}`), "
    f"con `{anom_sum['incompletos_fc_lt_0_04']}/31` filas por debajo de `0.04` y `{anom_sum['incompletos_fc_ge_0_04']}` filas entre `0.046` y "
    f"`{anom_sum['incompletos_fc_max']:.3f}` (precisando la síntesis textual de `03_datos_eda.tex`). "
    f"Sobre la cohorte filtrada (`horas_xm > 6`), permanecen `{anom_sum['n_sy_lt_0_3_valid']}` episodios con rendimiento específico `< 0.3` "
    f"(`{anom_sum['n_sy_lt_0_3_total']}` en los `12,756` totales; `{anom_sum['n_anomalos_combinados']}` registros anómalos combinados = "
    f"`{anom_sum['pct_anomalos_combinados']:.2f}%`). Asimismo hay `{anom_sum['n_sy_gt_1_5_valid']}` días con `SY > 1.5`, "
    "concentrados en `5F43` (17.93%) y `3EDL`/`3EFY` (8.33%)."
))

display(Image(filename=str(FIG_OUT_DIR / "eda_horas_y_anomalos.png")))
display(Image(filename=str(FIG_OUT_DIR / "eda_rendimiento_especifico.png")))""")

    md(r"""**Lectura:** La mayoría de días del panel reporta entre `12` y `14` horas solares activas (`94.94%`, `12,110/12,756` días–planta). Las `31` jornadas con $\le 6\text{ h}$ se excluyen por subregistro horario, mientras los `39` episodios con `horas_xm > 6` y rendimiento específico $<0{,}3$ se conservan en la cohorte válida porque reflejan restricciones operativas, mantenimientos o nubosidad convectiva subgrilla que un modelo robusto debe tolerar sin colapsar.""")

    # 12. Relación con irradiación
    md(r"""## 12. Relación con irradiación

Se analiza la relación entre el $\mathrm{FC}$ observado y las distintas fuentes de irradiación (`gti10`, `rad_bm`, `rad_e5`, `gtitrk`), separando la asociación temporal intraplanta de la asociación transversal entre plantas, así como la habilidad de los pronósticos `D+1` (*Previous Runs*) y subestacionales (`NOAA GEFSv12`).""")

    code(r"""irr_res = eda_mod.compute_irradiation_and_forecast_relations(df_v, df_pron, df_gefs)
display(irr_res["correlaciones_globales"])
if "gefs_por_horizonte" in irr_res:
    display(irr_res["gefs_por_horizonte"].loc[irr_res["gefs_por_horizonte"]["lead_dias"].isin([1, 7, 14, 21, 28])])

bm_e5 = irr_res["bm_vs_era5"]
intra_bm = irr_res["spearman_intraplanta_rad_bm"]
d1_ov = irr_res.get("d1_overlap", {})
display(Markdown(
    f"- **Intraplanta vs. entre plantas (`rad_bm`):** Spearman intraplanta entre `{intra_bm['min']:.3f}` y `{intra_bm['max']:.3f}` "
    f"(mediana `{intra_bm['mediana']:.3f}`); en contraste, la correlación de Spearman entre las medianas de las `17` plantas es "
    f"`{irr_res['spearman_entre_plantas_rad_bm']:.3f}` (`{irr_res['spearman_entre_plantas_gti10']:.3f}` con `gti10`).\n"
    f"- **Incertidumbre entre productos (`best_match` − `ERA5`):** diferencia media `{bm_e5['diff_media']:+.3f}` kWh/m²/día "
    f"(desv. est. `{bm_e5['diff_std']:.3f}`, $r = {bm_e5['pearson_r']:.3f}$).\n"
    f"- **Pronóstico `D+1` (`Previous Runs`):** sobre `{d1_ov.get('n_filas', 0):,}` días válidos coincidentes, `rad_pron` mantiene "
    f"$r = {d1_ov.get('corr_rad_pron_rad_bm', float('nan')):.3f}$ frente a `rad_bm`, $r = {d1_ov.get('corr_rad_pron_rad_e5', float('nan')):.3f}$ frente a `ERA5` "
    f"y $r = {d1_ov.get('corr_rad_pron_fc', float('nan')):.3f}$ frente a `fc`."
))

eda_mod.plot_irradiation_and_forecast_relations(df_v, df_pron, df_gefs, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_irradiacion_y_pronostico.png")))""")

    md(r"""**Lectura:** Este resultado desacopla el problema en dos niveles: dentro de cada central el $\mathrm{FC}$ diario responde de manera monótona y positiva a la irradiación, pero entre centrales el nivel basal de $\mathrm{FC}$ no sigue a la irradiación media del sitio sino a factores técnicos no medidos en la tabla (relación DC/AC, seguidores, disponibilidad). Asimismo, en `GEFSv12` la correlación entre irradiación pronosticada y `fc` decae de `0.474` en `lead = 1` día a `0.118` en `lead = 28` días.""")

    # 13. Estacionalidad
    md(r"""## 13. Estacionalidad

Se examina la evolución mensual del $\mathrm{FC}$ entre enero de 2024 y octubre de 2026 y por mes calendario para evaluar cambios de nivel entre temporadas secas y húmedas.""")

    code(r"""cal_month = (
    df_v.assign(mes=df_v["date"].dt.month)
    .groupby("mes", as_index=False)
    .agg(
        n_obs=("fc", "count"),
        fc_media=("fc", "mean"),
        fc_mediana=("fc", "median"),
        rad_bm_mediana=("rad_bm", "median"),
    )
)
display(cal_month.round(4))

eda_figs.make_estacionalidad_y_dependencia(df_base, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_estacionalidad.png")))""")

    md(r"""**Lectura:** Se observa variación estacional moderada en la mediana de la flota (máximo relativo en marzo `0.2690` y descensos hacia octubre–noviembre `0.2322`–`0.2301`), acompañada de desplazamientos de nivel propios de cada planta y región geográfica.""")

    # 14. Autocorrelación temporal
    md(r"""## 14. Autocorrelación temporal

Se calcula la autocorrelación muestral del $\mathrm{FC}$ diario por planta hasta el rezago $30$, comparándola con la autocorrelación del residuo respecto a la media móvil causal de $30$ días ($\mathrm{FC}_{i,t} - \bar{y}^{(30)}_{i,t-1}$).""")

    code(r"""dep_res = eda_mod.compute_temporal_and_spatial_dependence(df_v, eda_figs._haversine_km)
acf_raw = dep_res["acf_fc"]
acf_res = dep_res["acf_residuo_nivel"]

acf_summary = pd.DataFrame({
    "fc_min": acf_raw.drop(columns="code").min(),
    "fc_mediana": acf_raw.drop(columns="code").median(),
    "fc_max": acf_raw.drop(columns="code").max(),
    "residuo_30d_mediana": acf_res.drop(columns="code").median(),
}).round(4)
display(acf_summary)""")

    md(r"""**Lectura:** El $\mathrm{FC}$ diario exhibe autocorrelación positiva en el rezago 1 (entre `0.160` y `0.640`, mediana `0.327`) y persistencia multidiaria (mediana `0.076` a 7 días y `0.079` a 14 días). Al restar la media móvil causal de 30 días, la autocorrelación del residuo conserva memoria a corto plazo en el rezago 1 (`0.316`) pero se atenúa rápidamente hacia cero (`0.066` en rezago 3 y `0.011` en rezago 7). Esta estructura fundamenta usar `cf30`, `cf7` y `cf1` como anclas autorregresivas causales y emplear varianza robusta HAC en las pruebas estadísticas.""")

    # 15. Dependencia espacial
    md(r"""## 15. Dependencia espacial entre plantas

Se cuantifica la correlación contemporánea del $\mathrm{FC}$ diario para los $\binom{17}{2} = 136$ pares de centrales en función de la distancia geodésica y la pertenencia al mismo grupo espacial ($<100\text{ km}$).""")

    code(r"""pairs_df = dep_res["pares_espaciales"]
spatial_sum = (
    pairs_df.groupby("mismo_grupo", as_index=False)
    .agg(
        n_pares=("corr_fc", "count"),
        dist_min_km=("distancia_km", "min"),
        dist_max_km=("distancia_km", "max"),
        corr_min=("corr_fc", "min"),
        corr_mediana=("corr_fc", "median"),
        corr_max=("corr_fc", "max"),
    )
)
spatial_sum["mismo_grupo"] = spatial_sum["mismo_grupo"].map({True: "Misma zona (<100 km)", False: "Zonas distintas"})
display(spatial_sum.round(4))

display(Image(filename=str(FIG_OUT_DIR / "eda_dependencia.png")))""")

    md(r"""**Lectura:** Los `20` pares intrazona presentan correlación mediana de `0.782` (hasta `0.986` entre plantas colindantes como `3EDL`/`3EFY` y `3K8C`/`3K8E`), frente a una mediana de `0.306` entre los `116` pares de zonas distintas. En consecuencia, evaluar plantas no vistas exige validación *leave-one-group-out* por zonas completas (`G = 7`), y las pruebas de hipótesis no pueden tratar las `17` centrales como unidades independientes.""")

    # 16. Distribuciones meteorológicas
    md(r"""## 16. Distribuciones de variables meteorológicas

Se resumen los cuantiles de las variables meteorológicas diarias de `best_match`, `ERA5` y los pronósticos archivados `D+1` (`Previous Runs`), junto con sus histogramas y diagrama de dispersión hexagonal `best_match` vs. `ERA5`.""")

    code(r"""meteo_tbl = eda_mod.compute_meteorological_summary(df_v, df_pron)
display(meteo_tbl)

eda_figs.make_clima(df_base, out_dir=FIG_OUT_DIR, formats=("png",), close=True)
display(Image(filename=str(FIG_OUT_DIR / "eda_clima.png")))""")

    md(r"""**Lectura:** Las distribuciones meteorológicas no contienen ceros ni valores faltantes en `base_planta_dia.csv`: la irradiación horizontal `best_match` cubre de `0.85` a `7.46 kWh/m²/día` (mediana `5.65`), la temperatura media a 2 m de `19.16` a `36.02 °C` (mediana `27.28 °C`) y la velocidad del viento a 10 m tiene mediana `1.87 m/s`. La nubosidad y la humedad presentan asimetría hacia regímenes nubosos y húmedos propios de zonas tropicales.""")

    # 17. Hallazgos relevantes para SM-CFHR
    md(r"""## 17. Hallazgos relevantes para construir SM-CFHR

La siguiente matriz sintetiza el vínculo directo entre las regularidades empíricas verificadas en este EDA y las decisiones de diseño de `SM-CFHR` (`AdaptiveStructuredHuberRegressor` / `SMCFHRRegressor`):

| Hallazgo empírico cuantificado en el EDA | Consecuencia para el modelado | Componente específico en `SM-CFHR` |
|---|---|---|
| Rango de capacidades de `9.8` a `388.0 MW` (`39.59x`) y `7` ampliaciones discretas en `6` plantas. | Los residuos en `kWh` quedan dominados por centrales grandes y las ampliaciones alteran la escala física. | Normalización causal por $E^{\max}_{i,t} = 24\,000\,C_{i,t}$ vigente al origen y agregación $\mathrm{MAE}_{\mathrm{macro}}$ / $\mathrm{MAE}_{\mathrm{CF,macro}}$. |
| Asimetría izquierda en `FC` (`-0.251`), `31` jornadas $\le 6\text{ h}$ y `39` episodios con $\mathrm{SY} < 0{,}3$ en cohorte válida. | La pérdida cuadrática amplifica caídas operativas no explicadas por irradiación NWP. | Pérdida simétrica de Huber ($\delta = 1{,}35$) sobre respuesta estandarizada con mediana y $\mathrm{MAD}$ (`1.4826 * MAD`). |
| Fuerte asociación intraplanta con irradiación (Spearman `0.58`–`0.77`) pero desacoplamiento entre plantas (`-0.10`) y `ACF(1) = 0.327`. | Los predictores NWP explican variaciones diarias relativas, pero no el nivel base de una planta no vista. | Anclas causales de nivel y tendencia (`cf30`, `cf7`, `cf1` con amortiguamiento $0{,}85^{h-1}$) + anomalías climáticas respecto a su media móvil de 30 días. |
| Discrepancia entre productos NWP (`best_match` vs `ERA5`, DE `0.675`) y caída de correlación de `GEFSv12` entre $1$ y $28$ días (`0.474` $\to$ `0.118`). | El bloque NWP aporta ruido creciente con el horizonte y colinealidad entre radiación, nubosidad y humedad. | Regularización $L_2$ anisotrópica ($\alpha_{\mathrm{meteo}} = 0{,}10 > \alpha_{\mathrm{lin}} = 0{,}01$) y cotas de no negatividad $\mathcal{M}_+ = \{\mathrm{cf}_{30}, \mathrm{rad\_pron}\}$. |
| Alta correlación espacial intrazona (`0.782` en `20` pares $<100\text{ km}$) y autocorrelación temporal del panel. | Particiones aleatorias por fila o por planta individual introducen fuga espacial y subestiman varianza. | Validación *leave-one-group-out* por $G=7$ zonas en `ET`, embargo causal de `30 d` e inferencia Newey–West HAC (`v2.0.0`). |""")

    # 18. Limitaciones del EDA
    md(r"""## 18. Limitaciones del EDA

1. **Cohorte observacional no aleatoria:** las `17` centrales corresponden a los recursos solares de XM con capacidad registrada y coordenadas verificables al 31 de octubre de 2026 (`33` recursos sin ubicación quedaron fuera), concentrados principalmente en el Caribe y los Llanos Orientales.
2. **Sesgo de selección operativo:** excluir registros sin generación reportada por XM y jornadas con `horas_xm <= 6` (`31` filas, `0.24%`) restringe el análisis a operación activa o parcialmente activa y omite pruebas iniciales (`dias_desde_arranque < 60`).
3. **Ausencia de covariables tecnológicas detalladas:** el panel no registra relación $\mathrm{DC/AC}$, inclinación exacta, presencia de seguidores solares ni indisponibilidades declaradas; por ello el $\mathrm{FC}$ refleja rendimiento neto observado y no solo potencial solar del emplazamiento.
4. **Meteorología modelada por celda y celdas compartidas:** las variables `best_match` y `ERA5` provienen de grillas NWP/reanálisis (`2.0`–`5.7 km`) y dos pares de plantas (`3EDL`/`3EFY` y `3K8C`/`3K8E`) comparten exactamente la misma celda meteorológica (`15` sitios para `17` plantas).
5. **Trazabilidad parcial aguas arriba y nota editorial:** los conteos previos a `base_planta_dia.csv` (`30,964 -> 19,685 -> 13,651`) están documentados en `03_datos_eda.tex` pero no pueden recalcularse fila a fila por ausencia del volcado bruto inicial de XM. Asimismo, la inspección directa verifica que `7` de las `31` jornadas con `horas_xm <= 6` alcanzan $\mathrm{FC} \in [0{,}046, 0{,}103]$ (mediana `0.013`), matizando la redacción resumida del manuscrito.
6. **Reutilización adaptativa del panel:** las decisiones estructurales de `SM-CFHR` se informaron con la inspección de este mismo panel histórico (`2024`–`2026`), por lo que la evaluación OOF requiere contraste prospectivo futuro independiente.

---

### Referencias bibliográficas citadas
- Global Energy Monitor (2026). *Global Solar Power Tracker*.
- Jensen, A. R. et al. (2024). *Data Quality Assessment and Control*. NREL/TP-5D00-88300.
- NIST/SEMATECH (2003). *e-Handbook of Statistical Methods: Chapter 1, Exploratory Data Analysis*.
- Open-Meteo (2026a). *Historical Weather API*.
- Open-Meteo (2026b). *Previous Runs API*.
- Pipino, L. L., Lee, Y. W., & Wang, R. Y. (2002). Data Quality Assessment. *Communications of the ACM*, 45(4), 211–218.
- XM S.A. E.S.P. (2026). *API XM: métricas de generación real y capacidad efectiva neta del mercado de energía mayorista*.""")

    nb["cells"] = cells
    written: list[Path] = []
    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, out_path)
        written.append(out_path)
    return written


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_nb = repo_root / "notebooks" / "actuales" / "01_analisis_exploratorio_datos.ipynb"
    default_book = repo_root / "book" / "02_analisis_exploratorio_datos.ipynb"

    parser = argparse.ArgumentParser(description="Genera el notebook reconstruido de EDA para SM-CFHR.")
    parser.add_argument("--out", type=Path, nargs="*", default=[default_nb, default_book])
    args = parser.parse_args()

    paths = build_eda_notebook(args.out)
    for p in paths:
        print("Generated EDA notebook:", p)


if __name__ == "__main__":
    main()
