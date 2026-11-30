"""Estilo comun de figuras segun la guia de redaccion metodologica (seccion 3.9).

Reglas aplicadas: PDF vectorial desde Python; figura creada a su tamano final de
impresion (sin reescalar en LaTeX); fuente sans-serif con fuentes incrustadas
(pdf.fonttype 42); texto de la figura en ingles y con unidades; lineas >= 2 pt;
cuadricula tenue; leyenda sin marco; sin titulo dentro de la figura (el titulo va
en \\caption). Anchos: MAIN_W para el texto principal (\\textwidth = 372 pt) y
SUPP_W para el suplemento (article, margin=2.2 cm).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MAIN_W = 372.0 / 72.27   # 5.15 in: ancho de texto de la clase sn-jnl
SUPP_W = 6.3             # ancho util maximo indicado por la guia

# Paleta distinguible tambien en escala de grises (se combina con estilos de linea).
C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_GRAY = (
    "#0072B2", "#D55E00", "#009E73", "#B91C1C", "#6B46C1", "#4A5568")

FS_BASE = 12.0     # texto base y anotaciones
FS_AXLABEL = 13.0  # titulos de ejes
FS_TICK = 12.0     # numeros de ejes y leyenda
FS_DIAG = 12.0     # texto dentro de cajas de diagramas (guia: 12 pt en anotaciones)


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Latin Modern Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": FS_BASE,
        "axes.labelsize": FS_AXLABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_TICK,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#2B4C7E", lw=1.5, fs=FS_DIAG, ls="-", bold_first=False):
    """Caja redondeada con texto centrado. Verifica que el texto quepa en la caja."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls))
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color="#111827", linespacing=1.25)
    ax.figure._boxes_to_check.append((ax, t, x, y, w, h, text))
    return t


def arrow(ax, x1, y1, x2, y2, color="#2D3748", lw=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0))


def new_diagram(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])  # el dibujo ocupa toda la figura: 1 unidad = 1 pulgada
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.grid(False)
    fig._boxes_to_check = []
    return fig, ax


def check_fit(fig, name, pad=0.02):
    """Falla si algun texto sobresale de su caja (garantiza legibilidad a tamano final)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bad = []
    for ax, t, x, y, w, h, text in fig._boxes_to_check:
        bb = t.get_window_extent(rend).transformed(ax.transData.inverted())
        if bb.x0 < x + pad or bb.x1 > x + w - pad or bb.y0 < y + pad or bb.y1 > y + h - pad:
            bad.append((text.split("\n")[0], round(bb.width, 2), round(w, 2), round(bb.height, 2), round(h, 2)))
    if bad:
        raise RuntimeError(f"[{name}] texto fuera de caja: {bad}")


def save(fig, out_path, name):
    if getattr(fig, "_boxes_to_check", None):
        check_fit(fig, name)
    fig.savefig(out_path)
    plt.close(fig)
