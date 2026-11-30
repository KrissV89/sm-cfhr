"""Figuras conceptuales de SM-CFHR (PDF vectorial, texto en ingles, tamano final).

Estilo y reglas: ver figstyle.py (guia de redaccion metodologica, seccion 3.9).
Las figuras fig_sm_cfhr_arquitectura va en el texto principal (5.15 in);
las demas van en el suplemento (6.3 in). Los titulos van en \\caption, no en la figura.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import figstyle as fs
from figstyle import arrow, box, new_diagram, save
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fig_arquitectura() -> None:
    W, H = fs.MAIN_W, 5.35
    fig, ax = new_diagram(W, H)
    bw, bh, gx, gy = 2.4, 1.42, 0.35, 0.46
    x1, x2 = 0.0, bw + gx
    ys = [H - bh, H - 2 * bh - gy, H - 3 * bh - 2 * gy]

    box(ax, x1, ys[0], bw, bh, "1. Inputs\n$y_{i,s}$ (kWh/day)\n$C_{i,t}$ (MW)\n$E^{\\max}_{i,t}=24\\,000\\,C_{i,t}$",
        fc="#EDF2F7", ec="#2B4C7E")
    box(ax, x2, ys[0], bw, bh, "2. CF features\ncalendar (4), $\\mathrm{cf}_{30}$,\ndynamics (2), NWP (5),\nanomalies (5)",
        fc="#EBF8FF", ec="#2B6CB0")
    box(ax, x1, ys[1], bw, bh, "3. Preprocessing\n(training data only)\nstandardize $X\\to Z$\nMAD scaling of $y$",
        fc="#E6FFFA", ec="#2C7A7B")
    box(ax, x2, ys[1], bw, bh, "4. Convex fit\nHuber $\\rho_\\delta$ + $L_2$\n$w_j\\geq 0,\\ j\\in\\mathcal{M}_+$\nL-BFGS-B",
        fc="#FFF5F5", ec="#9B2C2C")
    box(ax, x1, ys[2], bw, bh, "5. Reconstruction\n$\\widehat{\\mathrm{cf}}_q=\\mathrm{clip}(\\cdot,0,1)$\n$\\hat{y}_q=\\widehat{\\mathrm{cf}}_q E^{\\max}_{i,t}H_{\\mathrm{dir}}$",
        fc="#FEFCBF", ec="#975A16")
    box(ax, x2, ys[2], bw, bh, "6. Variants, modes\nFixed ($B=0$)\nHPO ($B=25$)\n$D{+}1$, direct, recursive",
        fc="#F0FFF4", ec="#276749")

    ym = [y + bh / 2 for y in ys]
    arrow(ax, x1 + bw, ym[0], x2, ym[0])                      # 1 -> 2
    arrow(ax, x2 + bw / 2, ys[0], x2 + bw / 2, ys[0] - gy / 2)  # 2 -> down
    arrow(ax, x2 + bw / 2, ys[0] - gy / 2, x1 + bw / 2, ys[0] - gy / 2, style="-")
    arrow(ax, x1 + bw / 2, ys[0] - gy / 2, x1 + bw / 2, ys[1] + bh)  # -> 3
    arrow(ax, x1 + bw, ym[1], x2, ym[1])                      # 3 -> 4
    arrow(ax, x2 + bw / 2, ys[1], x2 + bw / 2, ys[1] - gy / 2)  # 4 -> down
    arrow(ax, x2 + bw / 2, ys[1] - gy / 2, x1 + bw / 2, ys[1] - gy / 2, style="-")
    arrow(ax, x1 + bw / 2, ys[1] - gy / 2, x1 + bw / 2, ys[2] + bh)  # -> 5
    arrow(ax, x1 + bw, ym[2], x2, ym[2])                      # 5 -> 6
    save(fig, OUT_DIR / "fig_sm_cfhr_arquitectura.pdf", "arquitectura")


def make_fig_huber_estructura() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fs.SUPP_W, 8.4))

    r = np.linspace(-3.5, 3.5, 500)
    delta = 1.35
    huber = np.where(np.abs(r) <= delta, 0.5 * r**2, delta * (np.abs(r) - 0.5 * delta))
    quad = 0.5 * r**2
    psi = np.where(np.abs(r) <= delta, r, delta * np.sign(r))

    ax1.plot(r, quad, "--", color=fs.C_GRAY, lw=2.0, label=r"Quadratic $\frac{1}{2}r^2$")
    ax1.plot(r, huber, "-", color=fs.C_BLUE, lw=2.6, label=r"Huber $\rho_\delta(r)$, $\delta=1.35$")
    ax1.plot(r, psi, "-.", color=fs.C_RED, lw=2.0, label=r"Derivative $\psi_\delta(r)$")
    ax1.axvline(-delta, color="#718096", ls=":", lw=2.0)
    ax1.axvline(delta, color="#718096", ls=":", lw=2.0)
    ax1.text(delta + 0.08, -2.35, r"$+\delta$", fontsize=fs.FS_BASE)
    ax1.text(-delta - 0.62, -2.35, r"$-\delta$", fontsize=fs.FS_BASE)
    ax1.set_ylim(-2.6, 5.8)
    ax1.set_xlabel(r"Standardized residual $r$ (dimensionless)")
    ax1.set_ylabel("Loss / gradient (a.u.)")
    ax1.legend(loc="upper center", ncol=1)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom")

    w_cf = np.linspace(-0.4, 1.2, 200)
    w_rad = np.linspace(-0.4, 1.2, 200)
    W_CF, W_RAD = np.meshgrid(w_cf, w_rad)
    Z_obj = 0.5 * (0.01 * (W_CF - 0.65) ** 2 + 0.10 * (W_RAD + 0.12) ** 2) + 0.002 * (W_CF - 0.65) * (W_RAD + 0.12)

    ax2.axvspan(0, 1.2, ymin=0.27, ymax=1.0, color="#D6EBFA", alpha=0.8, label=r"Feasible region $\mathcal{C}$")
    cs = ax2.contour(W_CF, W_RAD, Z_obj, levels=7, colors="#2C5282", linewidths=2.0, linestyles="-")
    ax2.clabel(cs, inline=True, fontsize=10.5, fmt="%.3f")
    ax2.axhline(0, color=fs.C_RED, lw=2.0)
    ax2.axvline(0, color=fs.C_RED, lw=2.0)
    ax2.plot(0.65, -0.12, "o", color=fs.C_GRAY, ms=9, label="Unconstrained optimum")
    ax2.plot(0.65, 0.0, "s", color=fs.C_RED, ms=9, label="Constrained KKT optimum")
    ax2.set_xlim(-0.35, 1.15)
    ax2.set_ylim(-0.35, 0.95)
    ax2.set_xlabel(r"$w_{\mathrm{cf30}}$ ($\alpha_{\mathrm{lin}}=0.01$)")
    ax2.set_ylabel(r"$w_{\mathrm{rad}}$ ($\alpha_{\mathrm{meteo}}=0.10$)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=fs.FS_AXLABEL, fontweight="bold", va="bottom")

    fig.tight_layout(h_pad=2.0)
    save(fig, OUT_DIR / "fig_huber_estructura.pdf", "huber")


def make_fig_validacion_anidada() -> None:
    W, H = fs.SUPP_W, 5.6
    fig, ax = new_diagram(W, H)
    ax.text(0.0, H - 0.1, "Outer loop: causal cut + leave-one-group-out in ET ($G=7$ zones)",
            fontsize=fs.FS_BASE, fontweight="bold", va="top")
    top = H - 0.65
    box(ax, 0.0, top - 0.95, 2.9, 0.95, "Outer training\n$t\\leq t_{0}$ (and $g(j)\\neq g(i)$ in ET)",
        fc="#EBF8FF", ec="#2B6CB0")
    box(ax, 3.0, top - 0.95, 1.1, 0.95, "Causal\nembargo", fc="#FEFCBF", ec="#B7791F", ls="--")
    box(ax, 4.2, top - 0.95, 2.1, 0.95, "External OOF\nevaluation", fc="#F0FFF4", ec="#276749")

    ax.text(0.0, top - 1.3, "Inner loop (HPO only): 3 causal splits inside the outer training set",
            fontsize=fs.FS_BASE, fontweight="bold", va="top")
    for k, (lbl) in enumerate(["Fold 1", "Fold 2", "Fold 3"]):
        y0 = top - 2.45 - k * 0.78
        w_tr = 2.6 + 0.55 * (2 - k)
        box(ax, 0.0, y0, w_tr, 0.6, f"{lbl}: inner training", fc="#EDF2F7", ec="#4A5568")
        box(ax, w_tr + 0.08, y0, 0.55, 0.6, "gap", fc="#FEFCBF", ec="#B7791F", ls="--")
        box(ax, w_tr + 0.71, y0, 1.35, 0.6, "validation", fc="#FFF5F5", ec="#9B2C2C")

    box(ax, 0.0, 0.0, W, 0.8,
        "Tuning budgets: Fixed $B=0$ | HPO $B=25$ (TPE)\nBaselines: 4-configuration grid",
        fc="#FAF5FF", ec="#553C9A")
    save(fig, OUT_DIR / "fig_validacion_anidada.pdf", "validacion")


def make_fig_despliegue_multihorizonte() -> None:
    W, H = fs.SUPP_W, 5.6
    fig, ax = new_diagram(W, H)
    box(ax, 0.0, H - 1.55, W, 1.55,
        "A. Direct cumulative scheme\n"
        "$H\\in\\{7,14,21,28\\}$ days, no weather\n"
        "Trained on complete windows ($t+H\\leq t_{0}$)\n"
        "One-step prediction ($H_{\\mathrm{dir}}=H$), no feedback",
        fc="#EBF8FF", ec="#2B6CB0")

    top = H - 1.85
    box(ax, 0.0, 0.0, W, top, "", fc="#F7FAFC", ec="#276749")
    ax.text(W / 2, top - 0.22, "B. Recursive causal scheme (with or without GEFSv12)",
            ha="center", va="center", fontsize=fs.FS_BASE - 0.4, fontweight="bold", color="#22543D")
    bw, bh = 2.85, 1.35
    y_top, y_bot = top - 0.45 - bh, 0.45
    box(ax, 0.15, y_top, bw, bh, "State at origin $t_{0}$\nfixed $C_{i,t_0}$; 30-day\nbuffer; 30-day NWP mean", fc="#EDF2F7", ec="#4A5568")
    box(ax, 0.15 + bw + 0.3, y_top, bw, bh, "Step $h=1,\\dots,H$\ndamping $\\gamma_h=0.85^{h-1}$\n+ GEFSv12 at $t_{0}+h$", fc="#E6FFFA", ec="#2C7A7B")
    box(ax, 0.15 + bw + 0.3, y_bot, bw, bh, "SM-CFHR prediction\n$\\hat{y}_{i,t_0+h\\mid t_0}$ (kWh/day)", fc="#FFF5F5", ec="#9B2C2C")
    box(ax, 0.15, y_bot, bw, bh, "Causal update\nappend own prediction\n(never future $y$)", fc="#FEFCBF", ec="#975A16")
    arrow(ax, 0.15 + bw, y_top + bh / 2, 0.15 + bw + 0.3, y_top + bh / 2)
    arrow(ax, 0.15 + bw + 0.3 + bw / 2, y_top, 0.15 + bw + 0.3 + bw / 2, y_bot + bh)
    arrow(ax, 0.15 + bw + 0.3, y_bot + bh / 2, 0.15 + bw, y_bot + bh / 2)
    arrow(ax, 0.15 + bw / 2, y_bot + bh, 0.15 + bw / 2, y_top)
    save(fig, OUT_DIR / "fig_despliegue_multihorizonte.pdf", "despliegue")


def make_fig_pipeline_reproduccion() -> None:
    W, H = fs.SUPP_W, 4.55
    fig, ax = new_diagram(W, H)
    bw, bh, gx = 2.95, 1.45, 0.4
    ytop = H - bh
    box(ax, 0.0, ytop, bw, bh, "1. Data and integrity\nSHA-256 checks\n17 plants, 28 scenarios\n22 references", fc="#EDF2F7", ec="#2B4C7E")
    box(ax, bw + gx, ytop, bw, bh, "2. Causal OOF engine\nFixed ($B=0$), HPO ($B=25$)\nexact recursive rollout\natomic checkpoints", fc="#EBF8FF", ec="#2B6CB0")
    box(ax, 0.0, ytop - bh - 0.4, bw, bh, "3. Retrospective inference\n(v2.0.0) DM-HLN-HAC,\nMCS, SPA; $D{+}1$ ablations", fc="#F0FFF4", ec="#276749")
    box(ax, bw + gx, ytop - bh - 0.4, bw, bh, "4. Reproducibility\nSHA-256 manifests\nautomated tests\nmanuscript, supplement", fc="#FAF5FF", ec="#553C9A")
    arrow(ax, bw, ytop + bh / 2, bw + gx, ytop + bh / 2)
    arrow(ax, bw + gx + bw / 2, ytop, bw + gx + bw / 2, ytop - 0.2)
    arrow(ax, bw + gx + bw / 2, ytop - 0.2, bw / 2, ytop - 0.2, style="-")
    arrow(ax, bw / 2, ytop - 0.2, bw / 2, ytop - 0.4)
    arrow(ax, bw, ytop - bh - 0.4 + bh / 2, bw + gx, ytop - bh - 0.4 + bh / 2)
    box(ax, 0.0, 0.0, 2 * bw + gx, 0.75,
        "Invariants: frozen math core (SHA-256), Lean 4 proofs\n(v4.36.0), strict key alignment, no silent drops",
        fc="#FEFCBF", ec="#975A16")
    save(fig, OUT_DIR / "fig_pipeline_reproduccion.pdf", "pipeline")


if __name__ == "__main__":
    fs.apply_style()
    make_fig_arquitectura()
    make_fig_huber_estructura()
    make_fig_validacion_anidada()
    make_fig_despliegue_multihorizonte()
    make_fig_pipeline_reproduccion()
    print("Generated 5 English conceptual PDFs in", OUT_DIR)
