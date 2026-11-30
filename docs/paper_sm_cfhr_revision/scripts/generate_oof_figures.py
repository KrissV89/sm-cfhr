"""Figuras de resultados OOF congelados (PDF vectorial, texto en ingles, tamano final).

Estilo y reglas: ver figstyle.py (guia de redaccion metodologica, seccion 3.9).
Todas las figuras se crean a MAIN_W (5.15 in = \\textwidth de la clase) y se
insertan con width=\\linewidth; los titulos van en \\caption.

Fuentes de datos (en este orden de busqueda):
  1) resultados/ del repositorio local de los autores (rutas originales);
  2) scripts/data_snapshot/ (copia de las dos tablas CSV publicadas que alimentan
     la figura de rankings).
fig_res_oof_planta_y_grupos y fig_res_oof_ablaciones_y_conformal requieren las
tablas originales de resultados/ (no incluidas en este snapshot).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figstyle as fs

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PAPER_DIR.parents[1]
OUT_DIR = PAPER_DIR / "figures"
OOF_DIR = ROOT_DIR / "resultados" / "evaluacion_ashr_oof"
V2_DIR = ROOT_DIR / "resultados" / "inferencia_revision_independiente_v2"
SNAP = Path(__file__).resolve().parent / "data_snapshot"

C_SM, C_ALT, C_WARN, C_ACC, C_OBS = fs.C_BLUE, fs.C_GREEN, fs.C_ORANGE, fs.C_PURPLE, "#0F172A"

SUITE_EN = {
    "D+1 (37-40)": "D+1",
    "Rec sin clima (43-46)": "Rec., no weather",
    "Directo sin clima (48-51)": "Direct, no weather",
    "Rec con clima (53-56)": "Rec., weather",
}


def _first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro ninguna de: " + ", ".join(str(p) for p in paths))


def fig01_rankings_y_fixed_hpo() -> None:
    df = pd.read_csv(_first_existing(
        V2_DIR / "05_metricas_corregidas" / "metricas_completas_28_escenarios_cf_y_kwh.csv",
        SNAP / "metricas_completas_28_escenarios_cf_y_kwh.csv"))
    cmp_fh = pd.read_csv(_first_existing(
        OOF_DIR / "metricas" / "comparacion_fixed_vs_hpo.csv",
        SNAP / "comparacion_fixed_vs_hpo.csv"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fs.MAIN_W, 5.9), gridspec_kw={"height_ratios": [1.2, 1.0]})

    reg = np.where(df["task"] == "espaciotemporal", "ET", "IP")
    df["grupo"] = df["suite"].map(SUITE_EN).fillna(df["suite"]) + " (" + reg + ")"
    g = df.groupby("grupo", as_index=False)[["rango_en_23_kWh", "rango_en_23_CF"]].mean().sort_values("rango_en_23_CF")
    y = np.arange(len(g))
    h = 0.38
    ax1.barh(y - h / 2, g["rango_en_23_kWh"], height=h, color=C_WARN, hatch="//", edgecolor="white", label="Rank on MAE (kWh)")
    ax1.barh(y + h / 2, g["rango_en_23_CF"], height=h, color=C_SM, label="Rank on MAE (CF)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(g["grupo"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean rank (lower is better)")
    ax1.grid(axis="x")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper right")
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    et = cmp_fh[cmp_fh["task"] == "espaciotemporal"]["rel_macro_HPO_vs_Fixed_pct"].to_numpy()
    ip = cmp_fh[cmp_fh["task"] == "intraplanta"]["rel_macro_HPO_vs_Fixed_pct"].to_numpy()
    bp = ax2.boxplot([et, ip], tick_labels=["Spatiotemporal\n(14 scenarios)", "Intra-plant\n(14 scenarios)"],
                     patch_artist=True, widths=0.5, medianprops=dict(color=C_OBS, linewidth=2.0),
                     whiskerprops=dict(linewidth=2.0), capprops=dict(linewidth=2.0), boxprops=dict(linewidth=2.0))
    for patch, col, hatch in zip(bp["boxes"], [C_SM, C_ACC], ["", "//"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
        patch.set_hatch(hatch)
    ax2.axhline(0.0, color=C_OBS, lw=2.0, ls="--")
    ax2.set_ylabel(r"Change in MAE$_{\mathrm{macro}}$ (%)" "\n(HPO $-$ Fixed)")
    ax2.set_ylim(-16, 17)
    ax2.text(0.5, 0.97, "Fixed wins 19/28 scenarios\n(14/14 in ET)\n59$\\times$ lower cost",
             transform=ax2.transAxes, ha="center", va="top", fontsize=fs.FS_BASE)
    ax2.grid(axis="x", visible=False)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(h_pad=1.6)
    fs.save(fig, OUT_DIR / "fig_res_oof_rankings_y_fixed_hpo.pdf", "rankings")


def fig02_planta_y_grupos(out_dir: Path = OUT_DIR) -> None:
    intra = pd.read_csv(V2_DIR / "05_metricas_corregidas" / "intra_por_planta_capacidad_corregido.csv")
    inter = pd.read_csv(V2_DIR / "05_metricas_corregidas" / "inter_grupo_et_vs_ip_pareado.csv").sort_values("grupo")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fs.MAIN_W, 6.0))
    ax1.scatter(intra["cap_MW_media"], intra["MAE_CF_ASHR"], color=C_SM, s=60, label="SM-CFHR-Fixed")
    ax1.scatter(intra["cap_MW_media"], intra["MAE_CF_MejorBib"], color=C_WARN, marker="^", s=60, label="Best library (kWh)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Mean installed capacity (MW, log scale)")
    ax1.set_ylabel("Per-plant MAE$_{\\mathrm{CF}}$ (dimensionless)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=1.0, handletextpad=0.3)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    x = np.arange(len(inter))
    w = 0.38
    ax2.bar(x - w / 2, inter["MAE_CF_ET"], width=w, color=C_SM, label="Spatiotemporal (ET)")
    ax2.bar(x + w / 2, inter["MAE_CF_IP"], width=w, color=C_ALT, hatch="//", edgecolor="white", label="Intra-plant (IP)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"G{int(r.grupo)}\n({int(r.n_pares)})" for r in inter.itertuples(index=False)])
    ax2.set_xlabel("Spatial group (matched pairs, n)")
    ax2.set_ylabel("Mean MAE$_{\\mathrm{CF}}$ (dimensionless)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, columnspacing=1.0, handletextpad=0.3)
    ax2.grid(axis="x", visible=False)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(h_pad=2.2)
    fs.save(fig, out_dir / "fig_res_oof_planta_y_grupos.pdf", "planta_y_grupos")


def fig03_ablaciones_y_conformal(out_dir: Path = OUT_DIR) -> None:
    abl = pd.read_csv(OOF_DIR / "ablaciones" / "tabla_ablaciones.csv").sort_values("mae_cf")
    conf_res = pd.read_csv(OOF_DIR / "incertidumbre" / "tabla_conformal_resumen.csv")
    conf_plt = pd.read_csv(OOF_DIR / "incertidumbre" / "tabla_conformal_por_planta.csv")
    p90 = conf_plt[conf_plt["nominal_coverage"] == 0.9].sort_values("empirical_coverage")

    lbl_map = {
        "sin_l2_estructurada": "No structured $L_2$",
        "SM-CFHR_completo": "Full SM-CFHR",
        "sin_monotonia": "No monotonicity",
        "escala_std_vs_mad": "STD vs. MAD scale",
        "sin_huber_L2": "No Huber ($L_2$ loss)",
        "energia_bruta_vs_cf": "Raw energy (no CF)",
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fs.MAIN_W, 6.3), gridspec_kw={"height_ratios": [0.8, 1.3]})
    y1 = np.arange(len(abl))
    cols = [C_WARN if v == "energia_bruta_vs_cf" else C_SM for v in abl["ablation_variant"]]
    ax1.barh(y1, abl["mae_cf"], color=cols)
    for idx, v in enumerate(abl["mae_cf"]):
        ax1.text(v + 0.004, idx, f"{v:.4f}", va="center", fontsize=fs.FS_TICK - 1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl_map.get(v, v) for v in abl["ablation_variant"]])
    ax1.set_xlim(0, max(abl["mae_cf"]) * 1.3)
    ax1.set_xlabel("MAE$_{\\mathrm{CF}}$, chronological $D{+}1$ cut")
    ax1.grid(axis="y", visible=False)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    y2 = np.arange(len(p90))
    ax2.barh(y2, 100.0 * p90["empirical_coverage"], color=C_SM)
    ax2.axvline(90.0, color=C_WARN, ls="--", lw=2.0, label="Nominal 90%")
    r90 = float(conf_res[conf_res["nominal_coverage"] == 0.9]["empirical_coverage"].iloc[0]) * 100.0
    ax2.axvline(r90, color=C_OBS, ls=":", lw=2.4, label=f"Pooled ({r90:.2f}%)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(p90["plant"], fontsize=fs.FS_TICK - 1)
    ax2.set_xlabel("Empirical coverage (%)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.55, 1.06), ncol=2, columnspacing=0.8, handletextpad=0.3, fontsize=fs.FS_TICK - 1)
    ax2.grid(axis="y", visible=False)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(h_pad=2.2)
    fs.save(fig, out_dir / "fig_res_oof_ablaciones_y_conformal.pdf", "ablaciones_conformal")


def copy_frozen_real_vs_pred_pdfs() -> None:
    p2_dir = V2_DIR / "06_exploratorio_p2"
    mapping = [
        ("real_vs_predicho_d1.pdf", "fig_res_oof_real_vs_pred_d1.pdf"),
        ("real_vs_predicho_multihorizonte_rec.pdf", "fig_res_oof_real_vs_pred_rec.pdf"),
        ("real_vs_predicho_directo_acumulado.pdf", "fig_res_oof_real_vs_pred_dir.pdf"),
    ]
    for src_name, dst_name in mapping:
        src = p2_dir / src_name
        if not src.exists():
            raise FileNotFoundError(f"Missing verified frozen figure: {src}")
        shutil.copy2(src, OUT_DIR / dst_name)


def main(only_snapshot: bool = False) -> None:
    fs.apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig01_rankings_y_fixed_hpo()
    if only_snapshot:
        print("Generated fig_res_oof_rankings_y_fixed_hpo.pdf (snapshot data) in", OUT_DIR)
        return
    fig02_planta_y_grupos()
    fig03_ablaciones_y_conformal()
    copy_frozen_real_vs_pred_pdfs()
    print("Generated 6 frozen-OOF result PDFs in", OUT_DIR)


if __name__ == "__main__":
    import sys
    main(only_snapshot="--snapshot" in sys.argv)
