"""Generator for the explanatory and audit notebook of SM-CFHR training & OOF protocol.

Creates `notebooks/actuales/02_entrenamiento_y_protocolo_oof.ipynb` consuming frozen
artifacts in `resultados/evaluacion_ashr_oof/`, `resultados/benchmark_multihorizonte*/`,
and `experiments/config_ashr_congelada.json` in read-only mode (ZERO training executed).
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "notebooks" / "actuales" / "02_entrenamiento_y_protocolo_oof.ipynb"


def build_notebook(out_path: Path = DEFAULT_OUT) -> Path:
    """Build the unexecuted training-protocol notebook at ``out_path``."""
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python (solarpv-eda)",
            "language": "python",
            "name": "solarpv-eda",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }

    cells: list[nbf.NotebookNode] = []

    # ------------------------------------------------------------------
    # Portada y Sección 1: Mapa de ejecución
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Entrenamiento, algoritmos y protocolo experimental (`SM-CFHR`)

> **Naturaleza de este cuaderno:** cuaderno explicativo y de auditoría técnica que documenta los algoritmos reales de entrenamiento, el protocolo causal anidado, la búsqueda de hiperparámetros con Optuna y las salidas reales almacenadas en `resultados/evaluacion_ashr_oof/` y `resultados/benchmark_multihorizonte*/` (**en modo 100 % solo lectura: no ejecuta ningún entrenamiento ni `.fit()`, ni altera las predicciones congeladas**).

## Índice de secciones
1. [1. Mapa de ejecución: cuadernos frente a scripts de entrenamiento](#1.-Mapa-de-ejecución:-cuadernos-frente-a-scripts-de-entrenamiento)
2. [2. Algoritmos reales del estudio (`SM-CFHR` y las 22 referencias)](#2.-Algoritmos-reales-del-estudio-(SM-CFHR-y-las-22-referencias))
3. [3. Protocolo de validación causal anidada y auditoría anti-fuga](#3.-Protocolo-de-validación-causal-anidada-y-auditoría-anti-fuga)
4. [4. Cobertura real del entrenamiento OOF (`Fixed` + `HPO`)](#4.-Cobertura-real-del-entrenamiento-OOF-(Fixed-+-HPO))
5. [5. Telemetría computacional: coste de entrenamiento `Fixed` frente a `HPO`](#5.-Telemetría-computacional:-coste-de-entrenamiento-Fixed-frente-a-HPO)
6. [6. Optimización de hiperparámetros con Optuna TPE (`B = 25` ensayos)](#6.-Optimización-de-hiperparámetros-con-Optuna-TPE-(B-=-25-ensayos))
7. [7. Ablaciones de mecanismos, importancia global y robustez](#7.-Ablaciones-de-mecanismos,-importancia-global-y-robustez)
8. [8. Salidas congeladas de los 28 escenarios (`Fixed` frente a `HPO`)](#8.-Salidas-congeladas-de-los-28-escenarios-(Fixed-frente-a-HPO))
9. [9. Comandos reproducibles y alcance](#9.-Comandos-reproducibles-y-alcance)

---

## 1. Mapa de ejecución: cuadernos frente a scripts de entrenamiento

En el proyecto **SM-CFHR**, los cuadernos principales de evaluación (`evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb`) consumen artefactos OOF ya congelados. Los entrenamientos reales se ejecutaron en **dos vías complementarias**:

1. **Cuadernos originales ejecutados ($D+1$, 22 referencias):** [`notebooks/experimentos/37`–`40`](https://github.com/KrissV89/sm-cfhr/tree/main/notebooks/experimentos) invocan `scripts/evaluacion/produccion_intraplanta.py` y guardan tablas y gráficas en `resultados/benchmark_produccion_definitivo/`.
2. **Scripts Python paralelos y multihorizonte:**
   - **24 escenarios multihorizonte de referencia:** `produccion_multihorizonte.py`, `produccion_multihorizonte_directo.py` y `produccion_multihorizonte_clima.py`.
   - **`SM-CFHR-Fixed` ($B=0$) y `SM-CFHR-HPO` ($B=25$ Optuna TPE) en los 28 escenarios:** `scripts/ejecutar_oof_paralelo.py` (`src/sm_cfhr/parallel/` y `src/ashr_oof_pipeline/`).
   - **Post-procesamiento e inferencia estadística `v2.0.0`:** `ejecutar_etapas_post_oof.py` y `ejecutar_revision_independiente_v2.py`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from __future__ import annotations

import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve()
while ROOT != ROOT.parent and not (ROOT / "experiments" / "config_ashr_congelada.json").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

OOF_DIR = ROOT / "resultados" / "evaluacion_ashr_oof"
FIG_DIR = OOF_DIR / "figuras"
CFG_PATH = ROOT / "experiments" / "config_ashr_congelada.json"
MANIFEST_PATH = OOF_DIR / "manifest_ashr_oof.json"

cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

sha_est = hashlib.sha256((ROOT / "src" / "adaptive_structured_huber.py").read_bytes()).hexdigest()
sha_cfg = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()

mapa_df = pd.DataFrame(
    [
        ("22 referencias D+1 (4 escenarios)", "Cuadernos .ipynb (37-40)", "notebooks/experimentos/37..40 + produccion_intraplanta.py", "Ejecutado (2026-11-21)"),
        ("22 referencias Rec sin clima (43-46, 8 esc.)", "Scripts Python", "scripts/evaluacion/produccion_multihorizonte.py", "Ejecutado (134 origenes)"),
        ("22 referencias Directo sin clima (48-51, 8 esc.)", "Scripts Python", "scripts/evaluacion/produccion_multihorizonte_directo.py", "Ejecutado (134 origenes)"),
        ("22 referencias Rec GEFSv12 (53-56, 8 esc.)", "Scripts Python", "scripts/evaluacion/produccion_multihorizonte_clima.py", "Ejecutado (134 origenes)"),
        ("SM-CFHR-Fixed (B=0, 28 esc.)", "Coordinador paralelo Python", "scripts/ejecutar_oof_paralelo.py (--variante fixed)", "14,625 / 14,625 unidades"),
        ("SM-CFHR-HPO (B=25 Optuna, 28 esc.)", "Coordinador paralelo Python", "scripts/ejecutar_oof_paralelo.py (--variante hpo)", "14,625 / 14,625 unidades"),
        ("Metricas, ablaciones, conformidad, inferencia v2", "Scripts post-OOF", "ejecutar_etapas_post_oof.py + ejecutar_revision_independiente_v2.py", "Congelado (2026-11-24 / v2)"),
    ],
    columns=["Componente", "Formato de ejecucion", "Ruta canonica", "Estado verificado"],
)
display(mapa_df)
print(f"SHA-256 src/adaptive_structured_huber.py : {sha_est}")
print(f"SHA-256 esperado en config congelada    : {cfg['sha256_src_adaptive_structured_huber']}")
print(f"Coincidencia criptografica estimador    : {sha_est == cfg['sha256_src_adaptive_structured_huber']}")
print(f"SHA-256 experiments/config_ashr_congelada.json: {sha_cfg}")"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 2: Algoritmos reales
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 2. Algoritmos reales del estudio (`SM-CFHR` y las 22 referencias)

El estimador propuesto (**SM-CFHR**, implementado en `AdaptiveStructuredHuberRegressor` y expuesto vía `SMCFHRRegressor` compatible con `scikit-learn`) normaliza la generación observada en factor de capacidad adimensional $y_k = E_k / (24{,}000 \cdot \\mathrm{cap}_{i,t}) \\in [0, 1]$, escala la respuesta con mediana y MAD calculadas **solo en entrenamiento** ($\\tilde{y}_k = (y_k - m_y)/\\sigma_y$), y resuelve el problema convexo con restricciones de caja mediante **L-BFGS-B con gradiente analítico exacto**:

$$\\min_{b \\in \\mathbb{R},\\; \\mathbf{w} \\in \\mathcal{C}} \\; \\frac{1}{n}\\sum_{k=1}^{n} \\rho_\\delta\\!\\left(\\tilde{y}_k - b - \\mathbf{z}_k^\\top \\mathbf{w}\\right) + \\frac{1}{2}\\mathbf{w}^\\top D_\\alpha \\mathbf{w}, \\qquad \\mathcal{C} = \\{\\mathbf{w} \\in \\mathbb{R}^p : w_j \\ge 0 \\;\\forall j \\in \\mathcal{M}_+\\}$$

En las líneas siguientes se inspeccionan directamente las funciones reales del paquete (`extract_cf_features` y `SMCFHRRegressor.fit`) y el catálogo exacto de las 22 referencias (`12` adaptaciones personalizadas + `9` bibliotecas estándar + `MM30`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from ashr_oof_pipeline.oof_runner import extract_cf_features
from scripts.evaluacion.produccion_intraplanta import CUSTOM, DISPLAY_LABELS, LIBRARIES
from sm_cfhr.estimator import SMCFHRRegressor

print("=== Parametros congelados de SM-CFHR-Fixed ===")
print(json.dumps(cfg["parametros_modelo"], indent=2, ensure_ascii=False))

print("\\n=== Codigo fuente real: extract_cf_features (src/ashr_oof_pipeline/oof_runner.py) ===")
print(inspect.getsource(extract_cf_features))

print("=== Codigo fuente real: SMCFHRRegressor.fit (src/sm_cfhr/estimator.py) ===")
print(inspect.getsource(SMCFHRRegressor.fit))

refs = []
for m in CUSTOM:
    refs.append((m, DISPLAY_LABELS.get(m, m), "Personalizado (residuos kWh)"))
for m in LIBRARIES:
    refs.append((m, DISPLAY_LABELS.get(m, m), "Biblioteca estandar (kWh)"))
refs.append(("MM30", DISPLAY_LABELS.get("MM30", "Media movil de 30 dias"), "Linea base ingenua (kWh)"))
refs_df = pd.DataFrame(refs, columns=["Codigo", "Nombre completo", "Familia"])
print(f"Total de modelos de referencia comparados: {len(refs_df)}")
display(refs_df)"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 3: Validación causal anidada y anti-fuga
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 3. Protocolo de validación causal anidada y auditoría anti-fuga

La evaluación respeta estrictamente el orden temporal y la separación espacial:
- **Transferencia espaciotemporal (`ET`):** validación externa *leave-one-group-out* ($G = 7$ zonas) cruzada con bloques temporales; en validación interna, exclusión espacial (`spatial_disjoint = True`) y embargo temporal (`30` días en $D+1$; $t_{\\mathrm{end}} \\le t_{\\mathrm{val}}$ en multihorizonte).
- **Pronóstico intraplanta (`IP`):** ventana expansiva causal por planta; cada transformación (`nanmedian`, centrado y escala MAD) se ajusta únicamente con los datos de entrenamiento de cada pliegue.
- **Alineación común:** todos los modelos (`SM-CFHR-Fixed`, `SM-CFHR-HPO` y las `22` referencias) se evalúan sobre exactamente las mismas claves `(code, origen/fecha)`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """nested_df = pd.read_csv(OOF_DIR / "particiones" / "nested_cv_audit.csv")
align_df = pd.read_csv(OOF_DIR / "inferencia" / "auditoria_alineacion_benchmarks.csv")

print("=== Muestra de particiones internas verificadas (nested_cv_audit.csv) ===")
display(nested_df[["mode_eval", "task", "horizon_days", "split_idx", "effective_gap_days", "spatial_disjoint", "n_train", "n_val"]].head(9))

print("=== Verificacion de alineacion de claves en los 28 escenarios ===")
print(f"Escenarios auditados            : {len(align_df)}")
print(f"Claves Fixed == HPO identicas   : {bool(align_df['fixed_hpo_keys_identical'].all())}")
print(f"Total faltantes en SM-CFHR      : {int(align_df['n_missing_in_ashr'].sum())}")
print(f"Total extra excluidos           : {int(align_df['n_extra_excluded'].sum())}")
display(align_df[["scenario_id", "suite", "n_ashr_raw", "n_bench_keys", "n_aligned_common", "fixed_hpo_keys_identical"]].head(10))

if (FIG_DIR / "fig06_nested_cv_esquema.png").exists():
    display(Image(filename=str(FIG_DIR / "fig06_nested_cv_esquema.png")))

fig, ax = plt.subplots(figsize=(11, 5.8))
plot_al = align_df.iloc[::-1].reset_index(drop=True)
colors = ["#1b6ca8" if "espaciotemporal" in s else "#2d8a68" for s in plot_al["scenario_id"]]
ax.barh(plot_al["scenario_id"], plot_al["n_aligned_common"], color=colors, alpha=0.9)
ax.set_xlabel("Observaciones OOF alineadas en comun")
ax.set_title("Cobertura comun alineada por escenario (ET en azul, IP en verde)")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
plt.show()"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 4: Cobertura real OOF
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 4. Cobertura real del entrenamiento OOF (`Fixed` + `HPO`)

El manifiesto consolidado `resultados/evaluacion_ashr_oof/manifest_ashr_oof.json` certifica la ejecución íntegra de las dos variantes en los 28 escenarios oficiales (`29,250` unidades totales = `14,625` `Fixed` + `14,625` `HPO`, `0` unidades faltantes, `0` inválidas y `412,146` filas de predicción OOF consolidadas)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """comp_df = pd.read_csv(OOF_DIR / "metricas" / "comparacion_fixed_vs_hpo.csv")

resumen_manifest = pd.DataFrame(
    [
        ("Estado", manifest["estatus"]),
        ("Procedencia", manifest["procedencia"]),
        ("Run ID", manifest["run_id"]),
        ("Protocolo HPO", manifest["hpo_protocol_version"]),
        ("Escenarios completados (28 x 2 variantes)", manifest["n_escenarios_28_completos"]),
        ("Unidades esperadas / faltantes / invalidas", f"{manifest['n_unidades_esperadas']} / {manifest['n_unidades_faltantes']} / {manifest['n_unidades_invalidas']}"),
        ("Total de filas OOF consolidadas", f"{manifest['total_filas_prediccion']:,}"),
        ("Hashes SHA-256 de predicciones registrados", len(manifest["hashes_sha256_predicciones"])),
        ("Consolidado en", manifest["consolidated_at"]),
    ],
    columns=["Campo del manifiesto", "Valor verificado"],
)
display(resumen_manifest)

suite_cov = (
    comp_df.groupby("suite", sort=False)
    .agg(
        escenarios=("scenario_id", "count"),
        obs_totales=("n_obs", "sum"),
        victorias_fixed_vs_hpo=("MAE_macro_Fixed", lambda s: int((s < comp_df.loc[s.index, "MAE_macro_HPO"]).sum())),
        victorias_fixed_vs_bestbib=("pct_Fixed_vs_BestBib", lambda s: int((s < 0).sum())),
    )
    .reset_index()
)
display(suite_cov)"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 5: Telemetría computacional
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 5. Telemetría computacional: coste de entrenamiento `Fixed` frente a `HPO`

Mientras `SM-CFHR-Fixed` ($B=0$) completó las `14,625` unidades en **`499.75 s` de pared** (`8.33 min`, `8` workers, RSS agregado pico `2,067.62 MB`), `SM-CFHR-HPO` ($B=25$ ensayos Optuna TPE sobre `3` particiones internas por unidad) requirió **`29,550.29 s` de pared** (`8.21 h` en dos sesiones con reanudación verificada, `12` workers, RSS agregado pico `4,201.10 MB`), es decir, un coste **59.1× mayor**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """tiempos = manifest["tiempos_por_escenario_s"]
rows_t = []
for sc in comp_df["scenario_id"]:
    tf = float(tiempos.get(f"fixed__{sc}", np.nan))
    th = float(tiempos.get(f"hpo__{sc}", np.nan))
    rows_t.append(
        {
            "scenario_id": sc,
            "tiempo_worker_fixed_s": tf,
            "tiempo_worker_hpo_s": th,
            "razon_hpo_sobre_fixed": th / tf if tf > 0 else np.nan,
        }
    )
t_df = pd.DataFrame(rows_t)
print(f"Suma tiempo acumulado de workers Fixed : {t_df['tiempo_worker_fixed_s'].sum():,.2f} s")
print(f"Suma tiempo acumulado de workers HPO   : {t_df['tiempo_worker_hpo_s'].sum():,.2f} s")
print(f"Razon mediana HPO / Fixed por escenario: {t_df['razon_hpo_sobre_fixed'].median():.1f}x")
display(t_df.head(10))

fig, ax = plt.subplots(figsize=(11, 7.2))
plot_t = t_df.iloc[::-1].reset_index(drop=True)
y_pos = np.arange(len(plot_t))
h = 0.38
ax.barh(y_pos - h / 2, plot_t["tiempo_worker_fixed_s"], height=h, label="SM-CFHR-Fixed (B=0)", color="#1b6ca8")
ax.barh(y_pos + h / 2, plot_t["tiempo_worker_hpo_s"], height=h, label="SM-CFHR-HPO (B=25 Optuna)", color="#d96b27")
ax.set_xscale("log")
ax.set_yticks(y_pos, plot_t["scenario_id"], fontsize=8.5)
ax.set_xlabel("Tiempo acumulado de workers (s, escala logaritmica)")
ax.set_title("Coste computacional por escenario: configuracion fija frente a Optuna TPE")
ax.legend(loc="lower right")
ax.grid(axis="x", which="both", alpha=0.25)
fig.tight_layout()
plt.show()

if (FIG_DIR / "fig10_aprendizaje_y_escalabilidad.png").exists():
    display(Image(filename=str(FIG_DIR / "fig10_aprendizaje_y_escalabilidad.png")))"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 6: Optuna TPE HPO
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 6. Optimización de hiperparámetros con Optuna TPE (`B = 25` ensayos)

En `SM-CFHR-HPO`, cada unidad externa ejecuta un estudio Optuna independiente (almacenamiento SQLite aislado, semilla `2026`) optimizando `MAE_macro_kWh` interno sobre `delta`, `alpha_lin` y `alpha_meteo` (cuando hay clima). A continuación se cargan **todos los registros reales** en `resultados/evaluacion_ashr_oof/hpo_trials/*.csv` y se compara la distribución de hiperparámetros seleccionados frente a la configuración fija congelada (`delta = 1.35`, `alpha_lin = 0.01`, `alpha_meteo = 0.10`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """trial_files = sorted((OOF_DIR / "hpo_trials").glob("*.csv"))
hpo_all = pd.concat([pd.read_csv(f).assign(scenario_id=f.stem) for f in trial_files], ignore_index=True)

valid_trials = hpo_all[hpo_all["trial_valid"].astype(bool)].copy()
best_per_fold = (
    valid_trials.sort_values(["scenario_id", "outer_fold", "inner_mae_macro_kwh", "trial_number"])
    .groupby(["scenario_id", "outer_fold"], as_index=False)
    .first()
)

print(f"Archivos de ensayos HPO cargados : {len(trial_files)}")
print(f"Total de ensayos registrados     : {len(hpo_all):,}")
print(f"Ensayos validos                  : {len(valid_trials):,} ({100.0 * len(valid_trials) / len(hpo_all):.2f}%)")
print(f"Pliegues externos optimizados    : {len(best_per_fold):,}")
print(
    f"Fixed vence a HPO en MAE_macro   : "
    f"{int((comp_df['MAE_macro_Fixed'] < comp_df['MAE_macro_HPO']).sum())}/{len(comp_df)} escenarios"
)

hp_summary = best_per_fold[["delta", "alpha_lin", "alpha_meteo"]].describe(percentiles=[0.25, 0.5, 0.75]).T
display(hp_summary[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]])

if (FIG_DIR / "fig07_optuna_convergencia.png").exists():
    display(Image(filename=str(FIG_DIR / "fig07_optuna_convergencia.png")))

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
specs = [
    ("delta", best_per_fold["delta"].to_numpy(float), 1.35, "delta seleccionado"),
    ("log10(alpha_lin)", np.log10(best_per_fold["alpha_lin"].clip(1e-8).to_numpy(float)), np.log10(0.01), "log10(alpha_lin) seleccionado"),
    ("log10(alpha_meteo)", np.log10(best_per_fold.loc[best_per_fold["alpha_meteo"] > 0, "alpha_meteo"].to_numpy(float)), np.log10(0.10), "log10(alpha_meteo) seleccionado"),
]
for ax, (title, vals, fixed_ref, xlabel) in zip(axes, specs):
    ax.hist(vals, bins=24, color="#2b6cb0", alpha=0.8, edgecolor="white")
    ax.axvline(fixed_ref, color="#c53030", linestyle="--", linewidth=1.8, label=f"Fixed ({fixed_ref:.2f})")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frecuencia (pliegues)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
fig.suptitle("Distribucion de hiperparametros elegidos por Optuna TPE frente a SM-CFHR-Fixed", y=1.03)
fig.tight_layout()
plt.show()

if (FIG_DIR / "fig08_sensibilidad_hp.png").exists():
    display(Image(filename=str(FIG_DIR / "fig08_sensibilidad_hp.png")))"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 7: Ablaciones, importancia y robustez
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 7. Ablaciones de mecanismos, importancia global y robustez

Las tablas y figuras congeladas en `resultados/evaluacion_ashr_oof/` cuantifican la contribución de cada componente estructural (`CF`, pérdida de Huber, regularización diferenciada $D_\\alpha$ y restricciones monótonas), la importancia estandarizada de los predictores y la estabilidad ante atípicos."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """abl_df = pd.read_csv(OOF_DIR / "ablaciones" / "tabla_ablaciones.csv")
imp_df = pd.read_csv(OOF_DIR / "interpretabilidad" / "tabla_importancia_global.csv")

print("=== Ablaciones controladas de mecanismos ===")
display(abl_df)

print("=== Importancia global estandarizada ===")
display(imp_df.head(12))

if (FIG_DIR / "fig09_ablacion.png").exists():
    display(Image(filename=str(FIG_DIR / "fig09_ablacion.png")))
if (FIG_DIR / "fig11_robustez_atipicos.png").exists():
    display(Image(filename=str(FIG_DIR / "fig11_robustez_atipicos.png")))"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 8: Salidas congeladas de los 28 escenarios (Fixed vs HPO)
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 8. Salidas congeladas de los 28 escenarios (`Fixed` frente a `HPO`)

Todas las predicciones, métricas por escenario y manifiestos multihorizonte se encuentran congelados en `resultados/evaluacion_ashr_oof/` y `resultados/benchmark_multihorizonte*/`. A continuación se muestran directamente las cifras guardadas de los **28 escenarios** (`SM-CFHR-Fixed` con $B=0$ frente a `SM-CFHR-HPO` con $B=25$ y su rango dentro de los 23 modelos), junto con el resumen de los **12 manifiestos multihorizonte** (`7, 14, 21, 28` días × `3` regímenes de referencia)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """cols_show = [
    "scenario_id", "suite", "task", "horizon_days",
    "MAE_macro_Fixed", "MAE_macro_HPO", "rel_macro_HPO_vs_Fixed_pct",
    "Rank_Fixed_en_23", "Rank_HPO_en_23",
]
print("=== Resultados congelados por escenario (SM-CFHR-Fixed vs SM-CFHR-HPO) ===")
display(comp_df[cols_show])

mh_rows = []
for bdir, label in [
    ("benchmark_multihorizonte", "Rec sin clima (43-46)"),
    ("benchmark_multihorizonte_directo", "Directo sin clima (48-51)"),
    ("benchmark_multihorizonte_clima", "Rec con clima GEFSv12 (53-56)"),
]:
    for h in (7, 14, 21, 28):
        mp = ROOT / "resultados" / bdir / f"horizonte_{h}_dias" / "manifest.json"
        if mp.exists():
            m_mh = json.loads(mp.read_text(encoding="utf-8"))
            mh_rows.append(
                {
                    "suite": label,
                    "horizon_days": m_mh.get("horizon_days", h),
                    "weather_enabled": m_mh.get("weather_enabled"),
                    "outer_origins_count": m_mh.get("outer_origins_count"),
                    "rango_fechas": f"{m_mh.get('global_date_range', ['?', '?'])[0]} a {m_mh.get('global_date_range', ['?', '?'])[1]}",
                }
            )
print(f"=== Manifiestos multihorizonte verificados ({len(mh_rows)}/12) ===")
display(pd.DataFrame(mh_rows))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), gridspec_kw={"width_ratios": [1.5, 1.0]})

plot_c = comp_df.iloc[::-1].reset_index(drop=True)
rel = plot_c["rel_macro_HPO_vs_Fixed_pct"].to_numpy(float)
bar_colors = ["#1b6ca8" if v > 0 else "#d96b27" for v in rel]
axes[0].barh(plot_c["scenario_id"], rel, color=bar_colors, alpha=0.9)
axes[0].axvline(0.0, color="#333333", linewidth=1.1)
axes[0].set_xlabel("Diferencia relativa HPO vs Fixed en MAE_macro (%)")
axes[0].set_title("Fixed vence a HPO en 19/28 escenarios (azul: gana Fixed)")
axes[0].tick_params(axis="y", labelsize=8)
axes[0].grid(axis="x", alpha=0.25)

rank_suite = (
    comp_df.groupby("suite", sort=False)[["Rank_Fixed_en_23", "Rank_HPO_en_23"]]
    .mean()
    .reset_index()
)
x = np.arange(len(rank_suite))
w = 0.35
axes[1].bar(x - w / 2, rank_suite["Rank_Fixed_en_23"], width=w, label="SM-CFHR-Fixed (B=0)", color="#1b6ca8")
axes[1].bar(x + w / 2, rank_suite["Rank_HPO_en_23"], width=w, label="SM-CFHR-HPO (B=25)", color="#d96b27")
axes[1].set_xticks(x, rank_suite["suite"], rotation=20, ha="right", fontsize=8.5)
axes[1].set_ylabel("Rango medio sobre 23 modelos (menor es mejor)")
axes[1].set_title("Rango medio por suite experimental")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.25)

fig.tight_layout()
plt.show()"""
        )
    )

    # ------------------------------------------------------------------
    # Sección 9: Comandos reproducibles y alcance
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """---

## 9. Comandos reproducibles y alcance

### Reproducción Nivel A (desde OOF congelado, sin reentrenar)
```bash
python -m sm_cfhr.cli report
python scripts/evaluacion/generar_notebook_ashr.py
python scripts/evaluacion/generar_notebook_auditoria_inferencia.py
```

### Reproducción Nivel B (entrenamientos completos, requiere datasets locales autorizados)
```bash
# Benchmarks multihorizonte (22 referencias, 24 escenarios)
python scripts/evaluacion/produccion_multihorizonte.py
python scripts/evaluacion/produccion_multihorizonte_directo.py
python scripts/evaluacion/produccion_multihorizonte_clima.py

# Evaluacion OOF definitiva SM-CFHR (Fixed + HPO)
python scripts/ejecutar_oof_paralelo.py --workers 8 --variante fixed --run-id oof_v1_0_3_fixed --confirm-oof
python scripts/ejecutar_oof_paralelo.py --workers 12 --variante hpo --n-trials 25 --run-id oof_v1_0_3_hpo --confirm-oof
```

### Alcance de este cuaderno
- Este cuaderno es estrictamente **solo lectura** sobre los artefactos congelados en `resultados/evaluacion_ashr_oof/` y `resultados/benchmark_multihorizonte*/`: no entrena modelos ni altera predicciones.
- La evaluación estadística completa (`DM-HLN-HAC`, Holm, `SPA`, `MCS`) se desarrolla en `evaluacion_cientifica_ashr_oof.ipynb` y `auditoria_inferencia_estadistica.ipynb`."""
        )
    )

    cells.append(nbf.v4.new_markdown_cell(r"""---

## 10. Conclusiones del entrenamiento y del protocolo

1. **Representación:** SM-CFHR se entrena y predice en factor de capacidad. El objetivo y los predictores (`cf30`, `cf7`, `cf1`) se dividen por la capacidad conocida en el origen ($24\,000 \cdot \mathrm{cap}$), y la predicción vuelve a $\text{kWh}$ con esa misma capacidad. Así las `17` plantas, de `9,8` a `388,0` MW, comparten una escala común.
2. **Sin fuga de información:** la validación interna es causal (embargo de `30` días en $D+1$, $t_{\mathrm{end}} \le t_{\mathrm{val}}$ en multihorizonte y *leave-one-group-out* en `ET`). Las pruebas del repositorio comprueban que corromper la energía o la capacidad posteriores al origen no cambia las predicciones.
3. **Configuración fija frente a HPO:** `SM-CFHR-Fixed` ($B = 0$) supera a `SM-CFHR-HPO` ($B = 25$ ensayos TPE) en `19/28` escenarios (`14/14` en `ET`) y cuesta unas `59` veces menos (`499,75 s` frente a `29 550,3 s`). La búsqueda de hiperparámetros no compensa su coste en esta cohorte.
4. **Ejecución completa:** ambas variantes cubren las `14 625` unidades experimentales de los `28` escenarios, sin unidades fallidas, faltantes ni inválidas.
5. **Límite:** la capacidad del origen se mantiene en todo el horizonte. Tras una ampliación (`6` de las `17` plantas cambian de capacidad en el periodo), el modelo tiende a subestimar la energía hasta que la nueva capacidad entra en el historial."""))

    nb.cells = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    return out_path


if __name__ == "__main__":
    p = build_notebook()
    print(f"Generated: {p}")
