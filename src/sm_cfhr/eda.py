"""Reusable Exploratory Data Analysis (EDA) helpers and real-data reconciliation for SM-CFHR."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import sha256_path

METEO_BASE_COLS = ("rad_bm", "gti10", "rad_e5", "temp_bm", "nube_bm", "humedad_bm", "viento_bm")

BASE_SCHEMA_UNITS: dict[str, str] = {
    "code": "identificador XM de planta",
    "date": "fecha operativa (YYYY-MM-DD)",
    "kwh": "kWh/día",
    "horas_xm": "horas con generación reportada (1–24 h)",
    "cap_MW": "MW (capacidad efectiva neta diaria)",
    "fc": "adimensional (kwh / (24_000 * cap_MW))",
    "primer_dia": "fecha primer registro con capacidad",
    "dias_desde_arranque": "días calendario desde primer_dia",
    "planta": "nombre oficial de la central",
    "lat": "grados decimales (WGS84)",
    "lon": "grados decimales (WGS84)",
    "grupo": "conglomerado espacial (<100 km, 1–7)",
    "rad_bm": "kWh/m²/día (Open-Meteo best_match)",
    "e_fis_bm": "kWh/kWp/día (estimación física best_match)",
    "nube_bm": "% (nubosidad diurna best_match)",
    "temp_bm": "°C (temperatura media 2 m best_match)",
    "humedad_bm": "% (humedad relativa 2 m best_match)",
    "viento_bm": "m/s (viento medio 10 m best_match)",
    "rad_e5": "kWh/m²/día (reanálisis ERA5)",
    "e_fis_e5": "kWh/kWp/día (estimación física ERA5)",
    "nube_e5": "% (nubosidad ERA5)",
    "gti10": "kWh/m²/día (irradiación plano inclinado 10°)",
    "gtitrk": "kWh/m²/día (irradiación seguidor 1 eje)",
    "fc_ayer": "adimensional (FC día calendario previo)",
}


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the SM-CFHR repository root containing `data/manifests/data_manifest.json`."""
    cur = (start or Path.cwd()).resolve()
    for cand in (cur, *cur.parents):
        if (cand / "data" / "manifests" / "data_manifest.json").exists():
            return cand
    raise FileNotFoundError("No se encontró la raíz del repositorio SM-CFHR con data/manifests/data_manifest.json.")


def load_eda_figure_generator(root: Path | None = None) -> Any:
    """Import `docs/paper_sm_cfhr/scripts/generate_eda_figures.py` without duplicating plotting code."""
    repo_root = find_repo_root(root)
    script_path = repo_root / "docs" / "paper_sm_cfhr" / "scripts" / "generate_eda_figures.py"
    if not script_path.exists():
        raise FileNotFoundError(f"No existe el generador de figuras EDA en {script_path}")
    spec = importlib.util.spec_from_file_location("sm_cfhr_generate_eda_figures", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No fue posible cargar {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_and_verify_datasets(
    root: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame]:
    """Load real datasets and verify sizes and SHA-256 digests against `data_manifest.json`.

    Raises FileNotFoundError if `base_generacion_clima/base_planta_dia.csv` is absent instead of
    generating synthetic data.
    """
    repo_root = find_repo_root(root)
    manifest_path = repo_root / "data" / "manifests" / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    loaded: dict[str, pd.DataFrame | None] = {}
    for item in manifest["datasets"]:
        rel = item["expected_path"]
        p = repo_root / rel
        if not p.exists():
            if item["name"] == "base_planta_dia.csv":
                raise FileNotFoundError(
                    f"Bloqueo de datos reales: falta el dataset requerido {p}. "
                    "Impórtelo con `python scripts/setup/import_local_data.py` sin usar datos sintéticos."
                )
            rows.append(
                {
                    "archivo": rel,
                    "existe": False,
                    "filas": 0,
                    "columnas": 0,
                    "bytes": 0,
                    "sha256_coincide": False,
                    "clasificacion": item["classification"],
                }
            )
            loaded[item["name"]] = None
            continue

        actual_sha = sha256_path(p)
        actual_bytes = int(p.stat().st_size)
        parse_cols = ["date"] if item["name"] in ("base_planta_dia.csv", "pronostico_diario.csv") else ["fecha_emision", "fecha_objetivo"]
        df_item = pd.read_csv(p, parse_dates=parse_cols)
        loaded[item["name"]] = df_item
        rows.append(
            {
                "archivo": rel,
                "existe": True,
                "filas": int(len(df_item)),
                "columnas": int(df_item.shape[1]),
                "bytes": actual_bytes,
                "sha256_coincide": actual_sha == item["sha256"],
                "clasificacion": item["classification"],
            }
        )

    base_df = loaded["base_planta_dia.csv"]
    assert base_df is not None
    return (
        base_df,
        loaded.get("pronostico_diario.csv"),
        loaded.get("pronostico_28d_gefs.csv"),
        pd.DataFrame(rows),
    )


def build_schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize columns, types, missing counts, units, and numeric bounds of `base_planta_dia.csv`."""
    rows = []
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        rows.append(
            {
                "columna": col,
                "tipo": str(s.dtype),
                "no_nulos": int(s.notna().sum()),
                "faltantes": int(s.isna().sum()),
                "min": f"{s.min():.4g}" if is_num else str(s.min())[:10],
                "max": f"{s.max():.4g}" if is_num else str(s.max())[:10],
                "unidad_o_rol": BASE_SCHEMA_UNITS.get(col, ""),
            }
        )
    return pd.DataFrame(rows)


def build_missing_and_gap_audit(
    df: pd.DataFrame,
    pron_df: pd.DataFrame | None = None,
    gefs_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check key uniqueness, missing values, and per-plant calendar completeness."""
    checks = [
        {
            "dataset": "base_planta_dia.csv",
            "duplicados_clave": int(df.duplicated(["code", "date"]).sum()),
            "nulos_objetivo_fc": int(df["fc"].isna().sum()),
            "nulos_meteo_base": int(df[list(METEO_BASE_COLS)].isna().sum().sum()),
            "nulos_fc_ayer": int(df["fc_ayer"].isna().sum()),
            "capacidad_no_positiva": int((df["cap_MW"] <= 0).sum()),
            "kwh_no_positivo": int((df["kwh"] <= 0).sum()),
            "fc_mayor_1_05": int((df["fc"] > 1.05).sum()),
            "dias_post_arranque_lt_60": int((df["dias_desde_arranque"] < 60).sum()),
        }
    ]
    if pron_df is not None:
        checks.append(
            {
                "dataset": "pronostico_diario.csv",
                "duplicados_clave": int(pron_df.duplicated(["code", "date"]).sum()),
                "nulos_objetivo_fc": 0,
                "nulos_meteo_base": int(pron_df[["rad_pron", "temp_pron", "nube_pron", "humedad_pron", "viento_pron"]].isna().sum().sum()),
                "nulos_fc_ayer": 0,
                "capacidad_no_positiva": 0,
                "kwh_no_positivo": 0,
                "fc_mayor_1_05": 0,
                "dias_post_arranque_lt_60": 0,
            }
        )
    if gefs_df is not None:
        checks.append(
            {
                "dataset": "pronostico_28d_gefs.csv",
                "duplicados_clave": int(gefs_df.duplicated(["code", "fecha_emision", "fecha_objetivo", "lead_dias"]).sum()),
                "nulos_objetivo_fc": 0,
                "nulos_meteo_base": int(gefs_df[["rad_pron", "temp_pron", "nube_pron", "humedad_pron", "viento_pron"]].isna().sum().sum()),
                "nulos_fc_ayer": 0,
                "capacidad_no_positiva": 0,
                "kwh_no_positivo": 0,
                "fc_mayor_1_05": 0,
                "dias_post_arranque_lt_60": 0,
            }
        )

    gap_rows = []
    for code, grp in df.groupby("code"):
        dmin, dmax = grp["date"].min(), grp["date"].max()
        cal_days = int((dmax - dmin).days) + 1
        n_obs = int(len(grp))
        n_valid = int((grp["horas_xm"] > 6).sum())
        gap_rows.append(
            {
                "code": code,
                "grupo": int(grp["grupo"].iloc[0]),
                "inicio_panel": dmin.strftime("%Y-%m-%d"),
                "fin_panel": dmax.strftime("%Y-%m-%d"),
                "dias_calendario_en_ventana": cal_days,
                "dias_en_panel": n_obs,
                "dias_validos_gt6h": n_valid,
                "huecos_calendario": cal_days - n_obs,
                "incompletos_le6h": n_obs - n_valid,
                "retencion_valida_pct": round(100.0 * n_valid / cal_days, 2),
            }
        )
    return pd.DataFrame(checks), pd.DataFrame(gap_rows).sort_values(["grupo", "code"]).reset_index(drop=True)


def build_cohort_reconciliation(
    df: pd.DataFrame,
    upstream_counts: tuple[tuple[str, int], ...],
    pron_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reconcile documented upstream XM counts with counts verified directly from the real CSVs."""
    n_panel = int(len(df))
    n_plants = int(df["code"].nunique())
    n_groups = int(df["grupo"].nunique())
    n_valid = int((df["horas_xm"] > 6).sum())
    n_incomp = int((df["horas_xm"] <= 6).sum())

    records = [
        {"etapa": label, "registros": cnt, "plantas": None, "grupos": None, "origen": "Documentado aguas arriba (03_datos_eda.tex / XM bruto)"}
        for label, cnt in upstream_counts
    ]
    records.extend(
        [
            {
                "etapa": "Panel consolidado base_planta_dia.csv (post-arranque >=60 d, >=100 d/planta)",
                "registros": n_panel,
                "plantas": n_plants,
                "grupos": n_groups,
                "origen": "Calculado desde base_planta_dia.csv",
            },
            {
                "etapa": "Registros incompletos excluidos (horas_xm <= 6)",
                "registros": n_incomp,
                "plantas": int(df.loc[df["horas_xm"] <= 6, "code"].nunique()),
                "grupos": int(df.loc[df["horas_xm"] <= 6, "grupo"].nunique()),
                "origen": "Calculado desde base_planta_dia.csv",
            },
            {
                "etapa": "Cohorte útil filtrada (horas_xm > 6)",
                "registros": n_valid,
                "plantas": n_plants,
                "grupos": n_groups,
                "origen": "Calculado desde base_planta_dia.csv",
            },
        ]
    )
    if pron_df is not None:
        df_v = df[df["horas_xm"] > 6]
        n_overlap_panel = int(len(df.merge(pron_df[["code", "date"]], on=["code", "date"], how="inner")))
        n_overlap_valid = int(len(df_v.merge(pron_df[["code", "date"]], on=["code", "date"], how="inner")))
        records.append(
            {
                "etapa": "Cruce base_planta_dia (>6 h) con pronostico_diario.csv (Previous Runs)",
                "registros": n_overlap_valid,
                "plantas": n_plants,
                "grupos": n_groups,
                "origen": f"Calculado ({n_overlap_panel:,} sobre 12,756 antes de filtrar <=6 h)",
            }
        )
    return pd.DataFrame(records)


def build_plant_and_group_tables(
    df: pd.DataFrame,
    haversine_fn: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, str, int]]]:
    """Compute per-plant characterization, per-group spatial metrics, and shared NWP grid pairs."""
    df_v = df[df["horas_xm"] > 6].copy()
    valid_counts = df_v.groupby("code")["date"].count()
    fc_med = df_v.groupby("code")["fc"].median()

    plant_tbl = (
        df.groupby(["code", "planta", "grupo"], as_index=False)
        .agg(
            n_total=("date", "count"),
            cap_min_MW=("cap_MW", "min"),
            cap_max_MW=("cap_MW", "max"),
            inicio=("date", "min"),
            fin=("date", "max"),
            lat=("lat", "first"),
            lon=("lon", "first"),
        )
        .sort_values(["grupo", "code"])
        .reset_index(drop=True)
    )
    plant_tbl["n_valid_gt6h"] = plant_tbl["code"].map(valid_counts).astype(int)
    plant_tbl["fc_mediana_gt6h"] = plant_tbl["code"].map(fc_med).round(4)
    plant_tbl["inicio"] = plant_tbl["inicio"].dt.strftime("%Y-%m-%d")
    plant_tbl["fin"] = plant_tbl["fin"].dt.strftime("%Y-%m-%d")

    coords = plant_tbl.set_index("code")[["lat", "lon", "grupo"]].to_dict("index")
    codes = sorted(coords.keys())
    group_rows = []
    for grp, sub in plant_tbl.groupby("grupo"):
        g_codes = sorted(sub["code"].tolist())
        intra = [
            haversine_fn(coords[g_codes[i]]["lat"], coords[g_codes[i]]["lon"], coords[g_codes[j]]["lat"], coords[g_codes[j]]["lon"])
            for i in range(len(g_codes))
            for j in range(i + 1, len(g_codes))
        ]
        inter = [
            haversine_fn(coords[c1]["lat"], coords[c1]["lon"], coords[c2]["lat"], coords[c2]["lon"])
            for c1 in g_codes
            for c2 in codes
            if coords[c2]["grupo"] != grp
        ]
        group_rows.append(
            {
                "grupo": int(grp),
                "n_plantas": int(len(g_codes)),
                "codigos": ", ".join(g_codes),
                "registros_panel": int(sub["n_total"].sum()),
                "pct_panel": round(100.0 * float(sub["n_total"].sum()) / len(df), 2),
                "registros_validos": int(sub["n_valid_gt6h"].sum()),
                "cap_max_total_MW": round(float(sub["cap_max_MW"].sum()), 1),
                "dist_max_intragrupo_km": round(max(intra), 2) if intra else 0.0,
                "dist_min_otro_grupo_km": round(min(inter), 2) if inter else np.nan,
            }
        )

    piv_r = df_v.pivot(index="date", columns="code", values="rad_bm")
    shared_pairs: list[tuple[str, str, int]] = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            sub_pair = piv_r[[codes[i], codes[j]]].dropna()
            if len(sub_pair) > 0 and np.allclose(sub_pair[codes[i]], sub_pair[codes[j]]):
                shared_pairs.append((codes[i], codes[j], int(len(sub_pair))))

    return plant_tbl, pd.DataFrame(group_rows), shared_pairs


def detect_capacity_steps(df: pd.DataFrame) -> pd.DataFrame:
    """Detect all discrete step-changes in daily registered capacity `cap_MW`."""
    rows = []
    for code, grp in df.sort_values("date").groupby("code"):
        g = grp.reset_index(drop=True)
        prev = g["cap_MW"].shift(1)
        changed = g["cap_MW"].ne(prev) & prev.notna()
        for idx in g.index[changed]:
            c_old = float(prev.loc[idx])
            c_new = float(g.loc[idx, "cap_MW"])
            rows.append(
                {
                    "code": code,
                    "planta": g.loc[idx, "planta"],
                    "grupo": int(g.loc[idx, "grupo"]),
                    "fecha_cambio": g.loc[idx, "date"].strftime("%Y-%m-%d"),
                    "cap_previa_MW": c_old,
                    "cap_nueva_MW": c_new,
                    "incremento_MW": round(c_new - c_old, 2),
                    "incremento_pct": round(100.0 * (c_new - c_old) / c_old, 2),
                }
            )
    return pd.DataFrame(rows).sort_values(["fecha_cambio", "code"]).reset_index(drop=True)


def audit_incomplete_and_anomalies(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Quantify incomplete days (`horas_xm <= 6`) and low/high specific-yield episodes."""
    df_all = df.copy()
    df_all["sy"] = df_all["fc"] * 24.0 / df_all["gti10"]
    df_v = df_all[df_all["horas_xm"] > 6].copy()
    inc = df_all[df_all["horas_xm"] <= 6].copy()

    anom_combined = (df_all["horas_xm"] <= 6) | (df_all["sy"] < 0.3)
    summary = {
        "n_total": int(len(df_all)),
        "n_valid_gt6h": int(len(df_v)),
        "n_incompletos_le6h": int(len(inc)),
        "pct_incompletos": float(len(inc) / len(df_all) * 100.0),
        "incompletos_fc_mediana": float(inc["fc"].median()),
        "incompletos_fc_p75": float(inc["fc"].quantile(0.75)),
        "incompletos_fc_max": float(inc["fc"].max()),
        "incompletos_fc_lt_0_04": int((inc["fc"] < 0.04).sum()),
        "incompletos_fc_ge_0_04": int((inc["fc"] >= 0.04).sum()),
        "pct_12_a_14h_panel": float(df_all["horas_xm"].between(12, 14).mean() * 100.0),
        "n_12_a_14h_panel": int(df_all["horas_xm"].between(12, 14).sum()),
        "sy_mediana_panel": float(df_all["sy"].median()),
        "sy_mediana_valid": float(df_v["sy"].median()),
        "n_sy_lt_0_3_valid": int((df_v["sy"] < 0.3).sum()),
        "n_sy_lt_0_3_total": int((df_all["sy"] < 0.3).sum()),
        "n_anomalos_combinados": int(anom_combined.sum()),
        "pct_anomalos_combinados": float(anom_combined.mean() * 100.0),
        "n_sy_gt_1_5_valid": int((df_v["sy"] > 1.5).sum()),
    }

    by_plant = (
        df_v.groupby("code", as_index=False)
        .agg(
            n_valid=("fc", "count"),
            sy_mediana=("sy", "median"),
            dias_sy_lt_0_3=("sy", lambda s: int((s < 0.3).sum())),
            dias_sy_gt_1_5=("sy", lambda s: int((s > 1.5).sum())),
            pct_sy_gt_1_5=("sy", lambda s: round(100.0 * float((s > 1.5).mean()), 2)),
        )
        .sort_values("dias_sy_gt_1_5", ascending=False)
        .reset_index(drop=True)
    )
    by_plant["sy_mediana"] = by_plant["sy_mediana"].round(3)
    return summary, by_plant


def compute_irradiation_and_forecast_relations(
    df_v: pd.DataFrame,
    pron_df: pd.DataFrame | None = None,
    gefs_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate FC-weather correlations, within- vs across-plant decoupling, and NWP skill decay."""
    cols = ["gti10", "rad_bm", "rad_e5", "gtitrk", "nube_bm", "temp_bm", "humedad_bm", "viento_bm"]
    corr_rows = []
    for col in cols:
        corr_rows.append(
            {
                "variable": col,
                "pearson_r": round(float(df_v["fc"].corr(df_v[col], method="pearson")), 4),
                "spearman_rho": round(float(df_v["fc"].corr(df_v[col], method="spearman")), 4),
            }
        )

    within_bm = df_v.groupby("code").apply(lambda g: g["fc"].corr(g["rad_bm"], method="spearman"), include_groups=False)
    within_gti = df_v.groupby("code").apply(lambda g: g["fc"].corr(g["gti10"], method="spearman"), include_groups=False)
    med_pl = df_v.groupby("code")[["fc", "rad_bm", "rad_e5", "gti10", "cap_MW"]].median()

    diff_bm_e5 = df_v["rad_bm"] - df_v["rad_e5"]
    res: dict[str, Any] = {
        "correlaciones_globales": pd.DataFrame(corr_rows),
        "spearman_intraplanta_rad_bm": {
            "min": float(within_bm.min()),
            "mediana": float(within_bm.median()),
            "max": float(within_bm.max()),
        },
        "spearman_intraplanta_gti10": {
            "min": float(within_gti.min()),
            "mediana": float(within_gti.median()),
            "max": float(within_gti.max()),
        },
        "spearman_entre_plantas_rad_bm": float(med_pl["fc"].corr(med_pl["rad_bm"], method="spearman")),
        "spearman_entre_plantas_gti10": float(med_pl["fc"].corr(med_pl["gti10"], method="spearman")),
        "bm_vs_era5": {
            "diff_media": float(diff_bm_e5.mean()),
            "diff_std": float(diff_bm_e5.std()),
            "pearson_r": float(df_v["rad_bm"].corr(df_v["rad_e5"])),
        },
    }

    if pron_df is not None:
        m = df_v.merge(pron_df, on=["code", "date"], how="inner")
        res["d1_overlap"] = {
            "n_filas": int(len(m)),
            "corr_rad_pron_rad_bm": float(m["rad_pron"].corr(m["rad_bm"])),
            "corr_rad_pron_rad_e5": float(m["rad_pron"].corr(m["rad_e5"])),
            "corr_rad_pron_fc": float(m["rad_pron"].corr(m["fc"])),
        }

    if gefs_df is not None:
        mg = gefs_df.merge(df_v[["code", "date", "fc", "rad_bm"]], left_on=["code", "fecha_objetivo"], right_on=["code", "date"], how="inner")
        lead_rows = []
        for lead, grp in mg.groupby("lead_dias"):
            lead_rows.append(
                {
                    "lead_dias": int(lead),
                    "n_pares": int(len(grp)),
                    "corr_rad_pron_rad_bm": round(float(grp["rad_pron"].corr(grp["rad_bm"])), 4),
                    "corr_rad_pron_fc": round(float(grp["rad_pron"].corr(grp["fc"])), 4),
                }
            )
        res["gefs_por_horizonte"] = pd.DataFrame(lead_rows).sort_values("lead_dias").reset_index(drop=True)

    return res


def compute_temporal_and_spatial_dependence(
    df_v: pd.DataFrame,
    haversine_fn: Any,
) -> dict[str, Any]:
    """Compute per-plant ACF (raw FC and level-detrended residual) and pairwise spatial correlations."""
    lags = (1, 2, 3, 7, 14, 21, 30)
    raw_rows, res_rows = [], []
    for code, grp in df_v.groupby("code"):
        s = grp.sort_values("date").set_index("date")["fc"].asfreq("D")
        roll30 = s.rolling(30, min_periods=15).mean().shift(1)
        resid = s - roll30
        raw_rows.append({"code": code, **{f"lag_{k}": float(s.autocorr(lag=k)) for k in lags}})
        res_rows.append({"code": code, **{f"lag_{k}": float(resid.autocorr(lag=k)) for k in lags}})

    raw_df = pd.DataFrame(raw_rows)
    res_df = pd.DataFrame(res_rows)

    piv_fc = df_v.pivot(index="date", columns="code", values="fc")
    corr_mat = piv_fc.corr()
    meta = df_v.groupby("code").agg(lat=("lat", "first"), lon=("lon", "first"), grp=("grupo", "first")).to_dict("index")
    codes = sorted(meta.keys())
    pair_rows = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            c1, c2 = codes[i], codes[j]
            pair_rows.append(
                {
                    "planta_1": c1,
                    "planta_2": c2,
                    "mismo_grupo": meta[c1]["grp"] == meta[c2]["grp"],
                    "distancia_km": round(haversine_fn(meta[c1]["lat"], meta[c1]["lon"], meta[c2]["lat"], meta[c2]["lon"]), 2),
                    "corr_fc": round(float(corr_mat.loc[c1, c2]), 4),
                }
            )
    pairs_df = pd.DataFrame(pair_rows)
    return {"acf_fc": raw_df, "acf_residuo_nivel": res_df, "pares_espaciales": pairs_df}


def compute_meteorological_summary(
    df_v: pd.DataFrame,
    pron_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Summarize quantiles of daily realized/modeled and archived forecast weather variables."""
    specs = [
        ("rad_bm", "kWh/m²/día", "Irradiación horizontal (best_match)", df_v["rad_bm"]),
        ("gti10", "kWh/m²/día", "Irradiación plano inclinado 10°", df_v["gti10"]),
        ("rad_e5", "kWh/m²/día", "Irradiación horizontal (ERA5)", df_v["rad_e5"]),
        ("temp_bm", "°C", "Temperatura aire 2 m (best_match)", df_v["temp_bm"]),
        ("nube_bm", "%", "Nubosidad diurna (best_match)", df_v["nube_bm"]),
        ("humedad_bm", "%", "Humedad relativa (best_match)", df_v["humedad_bm"]),
        ("viento_bm", "m/s", "Velocidad del viento 10 m (best_match)", df_v["viento_bm"]),
    ]
    if pron_df is not None:
        specs.extend(
            [
                ("rad_pron", "kWh/m²/día", "Irradiación pronosticada D+1 (Previous Runs)", pron_df["rad_pron"]),
                ("temp_pron", "°C", "Temperatura pronosticada D+1", pron_df["temp_pron"]),
                ("nube_pron", "%", "Nubosidad pronosticada D+1", pron_df["nube_pron"]),
                ("humedad_pron", "%", "Humedad pronosticada D+1", pron_df["humedad_pron"]),
                ("viento_pron", "m/s", "Viento pronosticado D+1", pron_df["viento_pron"]),
            ]
        )

    rows = []
    for var, unit, desc, s in specs:
        s_clean = s.dropna()
        rows.append(
            {
                "variable": var,
                "unidad": unit,
                "descripcion": desc,
                "n": int(len(s_clean)),
                "min": round(float(s_clean.min()), 2),
                "q25": round(float(s_clean.quantile(0.25)), 2),
                "mediana": round(float(s_clean.median()), 2),
                "media": round(float(s_clean.mean()), 2),
                "q75": round(float(s_clean.quantile(0.75)), 2),
                "max": round(float(s_clean.max()), 2),
            }
        )
    return pd.DataFrame(rows)


def _save_fig(fig: plt.Figure, stem: str, out_dir: Path | None, formats: tuple[str, ...], close: bool) -> plt.Figure:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in formats:
            fig.savefig(out_dir / f"{stem}.{ext.lstrip('.')}", bbox_inches="tight", dpi=300)
    if close:
        plt.close(fig)
    return fig


def plot_capacity_steps_and_scale(
    df: pd.DataFrame,
    steps_df: pd.DataFrame,
    out_dir: Path | None = None,
    formats: tuple[str, ...] = ("png",),
    close: bool = True,
) -> plt.Figure:
    """Plot scale heterogeneity in kWh vs CF and discrete capacity expansions."""
    df_v = df[df["horas_xm"] > 6].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    pl = (
        df_v.groupby("code", as_index=False)
        .agg(cap_med=("cap_MW", "median"), kwh_med=("kwh", "median"), kwh_iqr=("kwh", lambda s: s.quantile(0.75) - s.quantile(0.25)))
        .sort_values("cap_med")
    )
    ax1.errorbar(pl["cap_med"], pl["kwh_med"] / 1000.0, yerr=pl["kwh_iqr"] / 2000.0, fmt="o", color="#1D4ED8", ecolor="#93C5FD", capsize=3)
    offsets = {"5F43": (5, 4), "3IRX": (6, -10), "3HF5": (-32, 6), "3DDT": (5, 4), "GYPO": (-34, -4)}
    for r in pl.itertuples():
        if r.code in offsets:
            ax1.annotate(r.code, (r.cap_med, r.kwh_med / 1000.0), textcoords="offset points", xytext=offsets[r.code], fontsize=8.5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Capacidad efectiva neta mediana (MW, escala log)")
    ax1.set_ylabel("Generación diaria mediana ± RIC/2\n(MWh/día, escala log)")
    ax1.set_title(f"(a) Heterogeneidad de escala ({pl['cap_med'].min():.1f}–{df['cap_MW'].max():.1f} MW; {df['cap_MW'].max()/pl['cap_med'].min():.1f}x)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)

    expanded_codes = sorted(steps_df["code"].unique().tolist())
    cmap = plt.get_cmap("tab10")
    for idx, code in enumerate(expanded_codes):
        sub = df[df["code"] == code].sort_values("date")
        base_cap = float(sub["cap_MW"].iloc[0])
        ax2.step(sub["date"], 100.0 * (sub["cap_MW"] / base_cap - 1.0), where="post", lw=1.8, color=cmap(idx % 10),
                 label=f"{code} ({base_cap:.0f}→{sub['cap_MW'].max():.0f} MW)")
    ax2.set_xlabel("Fecha")
    ax2.set_ylabel("Incremento acumulado de capacidad (%)")
    ax2.set_title(f"(b) {len(steps_df)} ampliaciones discretas en {len(expanded_codes)} plantas")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    return _save_fig(fig, "eda_capacidad_ampliaciones", out_dir, formats, close)


def plot_irradiation_and_forecast_relations(
    df_v: pd.DataFrame,
    pron_df: pd.DataFrame | None = None,
    gefs_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    formats: tuple[str, ...] = ("png",),
    close: bool = True,
) -> plt.Figure:
    """Plot within- vs across-plant FC-irradiation relationship and forecast lead decay."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))

    # (a) Within-plant linear trends (P10-P90) vs across-plant medians
    ax1 = axes[0]
    med_pl = df_v.groupby("code")[["rad_bm", "fc"]].median()
    for _, grp in df_v.groupby("code"):
        x = grp["rad_bm"].to_numpy()
        y = grp["fc"].to_numpy()
        q10, q90 = np.percentile(x, [10, 90])
        slope, intercept = np.polyfit(x, y, 1)
        xg = np.array([q10, q90])
        ax1.plot(xg, slope * xg + intercept, color="#2563EB", alpha=0.55, lw=1.4)
    ax1.scatter(med_pl["rad_bm"], med_pl["fc"], color="#DC2626", s=38, zorder=5, label="Medianas por planta (n=17)")
    m_all, b_all = np.polyfit(med_pl["rad_bm"], med_pl["fc"], 1)
    xm = np.linspace(med_pl["rad_bm"].min(), med_pl["rad_bm"].max(), 50)
    ax1.plot(xm, m_all * xm + b_all, "r--", lw=1.6, label=f"Ajuste entre medianas (ρ={med_pl['fc'].corr(med_pl['rad_bm'], method='spearman'):.2f})")
    ax1.set_xlabel(r"Irradiación Best-match ($\mathrm{kWh/m^2/d\acute{\imath}a}$)")
    ax1.set_ylabel("Factor de capacidad (FC)")
    ax1.set_title("(a) Intraplanta vs. entre plantas")
    ax1.legend(fontsize=8.2, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # (b) D+1 archived forecast vs realized best_match
    ax2 = axes[1]
    if pron_df is not None:
        m = df_v.merge(pron_df, on=["code", "date"], how="inner")
        hb = ax2.hexbin(m["rad_pron"], m["rad_bm"], gridsize=28, cmap="Blues", mincnt=1, bins="log")
        fig.colorbar(hb, ax=ax2, label="conteo log")
        ax2.plot([1.0, 7.5], [1.0, 7.5], "k--", lw=1.3)
        ax2.set_title(f"(b) Pronóstico D+1 vs. Best-match (r={m['rad_pron'].corr(m['rad_bm']):.2f})")
        ax2.set_xlabel(r"Irradiación pronosticada D+1 ($\mathrm{kWh/m^2/d\acute{\imath}a}$)")
        ax2.set_ylabel(r"Irradiación Best-match ($\mathrm{kWh/m^2/d\acute{\imath}a}$)")
    else:
        ax2.text(0.5, 0.5, "Sin pronostico_diario.csv", ha="center", va="center")
    ax2.grid(True, linestyle=":", alpha=0.45)

    # (c) GEFSv12 correlation decay across lead days 1..28
    ax3 = axes[2]
    if gefs_df is not None:
        mg = gefs_df.merge(df_v[["code", "date", "fc", "rad_bm"]], left_on=["code", "fecha_objetivo"], right_on=["code", "date"], how="inner")
        decay = mg.groupby("lead_dias", as_index=False).apply(
            lambda g: pd.Series({
                "r_rad": float(g["rad_pron"].corr(g["rad_bm"])),
                "r_fc": float(g["rad_pron"].corr(g["fc"])),
            }),
            include_groups=False,
        )
        ax3.plot(decay["lead_dias"], decay["r_rad"], "o-", ms=3.8, color="#1D4ED8", label="r(rad_GEFS, rad_bm)")
        ax3.plot(decay["lead_dias"], decay["r_fc"], "s--", ms=3.8, color="#DC2626", label="r(rad_GEFS, FC)")
        ax3.set_xlabel("Horizonte GEFSv12 (días)")
        ax3.set_ylabel("Correlación de Pearson")
        ax3.set_title("(c) Degradación NWP subestacional (1–28 d)")
        ax3.legend(fontsize=8.2, frameon=True)
    else:
        ax3.text(0.5, 0.5, "Sin pronostico_28d_gefs.csv", ha="center", va="center")
    ax3.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=2.2)
    return _save_fig(fig, "eda_irradiacion_y_pronostico", out_dir, formats, close)


__all__ = [
    "BASE_SCHEMA_UNITS",
    "METEO_BASE_COLS",
    "audit_incomplete_and_anomalies",
    "build_cohort_reconciliation",
    "build_missing_and_gap_audit",
    "build_plant_and_group_tables",
    "build_schema_summary",
    "compute_irradiation_and_forecast_relations",
    "compute_meteorological_summary",
    "compute_temporal_and_spatial_dependence",
    "detect_capacity_steps",
    "find_repo_root",
    "load_and_verify_datasets",
    "load_eda_figure_generator",
    "plot_capacity_steps_and_scale",
    "plot_irradiation_and_forecast_relations",
]
