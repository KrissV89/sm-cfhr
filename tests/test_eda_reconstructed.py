"""Tests for the reconstructed EDA module, figure generator, notebooks, and Jupyter Book integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat as nbf
import pytest

from sm_cfhr import eda as eda_mod

ROOT = Path(__file__).resolve().parents[1]
EDA_NB = ROOT / "notebooks" / "actuales" / "01_analisis_exploratorio_datos.ipynb"
BOOK_NB = ROOT / "book" / "02_analisis_exploratorio_datos.ipynb"
GEN_NB_SCRIPT = ROOT / "scripts" / "eda" / "generar_notebook_eda.py"
FIG_OUT_DIR = ROOT / "resultados" / "eda_reconstruido" / "figuras"

FORBIDDEN_PATTERNS = (
    "guion para la defensa",
    "exposición de 20 minutos",
    "criterio docente",
    "criterio verbal",
    "qué estamos viendo:",
    "qué encontramos:",
    "qué significa:",
    "¡perfecto",
    "vamos a descubrir",
    "como asistente",
    "según el prompt",
)


def _collect_text(nb: nbf.NotebookNode) -> str:
    parts: list[str] = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            parts.append(cell.source)
        elif cell.cell_type == "code":
            for out in cell.get("outputs", []):
                if "text" in out:
                    val = out["text"]
                    parts.append("".join(val) if isinstance(val, list) else str(val))
                data = out.get("data", {})
                for mime in ("text/markdown", "text/plain"):
                    if mime in data:
                        val = data[mime]
                        parts.append("".join(val) if isinstance(val, list) else str(val))
    return "\n".join(parts)


def test_missing_dataset_raises_without_synthetic_fallback(tmp_path: Path) -> None:
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    manifest_src = ROOT / "data" / "manifests" / "data_manifest.json"
    (tmp_path / "data" / "manifests" / "data_manifest.json").write_text(
        manifest_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="Bloqueo de datos reales"):
        eda_mod.load_and_verify_datasets(tmp_path)


def test_real_data_reconciliation_counts() -> None:
    base_csv = ROOT / "base_generacion_clima" / "base_planta_dia.csv"
    if not base_csv.exists():
        pytest.skip("base_planta_dia.csv not present in environment")

    df_base, df_pron, df_gefs, verif_df = eda_mod.load_and_verify_datasets(ROOT)
    assert verif_df["sha256_coincide"].all()
    assert len(df_base) == 12756
    assert df_base["code"].nunique() == 17
    assert df_base["grupo"].nunique() == 7

    anom_sum, _ = eda_mod.audit_incomplete_and_anomalies(df_base)
    assert anom_sum["n_total"] == 12756
    assert anom_sum["n_valid_gt6h"] == 12725
    assert anom_sum["n_incompletos_le6h"] == 31
    assert anom_sum["n_sy_lt_0_3_valid"] == 39
    assert anom_sum["n_sy_lt_0_3_total"] == 68
    assert anom_sum["n_anomalos_combinados"] == 70

    steps_df = eda_mod.detect_capacity_steps(df_base)
    assert len(steps_df) == 7
    assert steps_df["code"].nunique() == 6

    checks_df, _ = eda_mod.build_missing_and_gap_audit(df_base, df_pron, df_gefs)
    assert int(checks_df["duplicados_clave"].sum()) == 0


def test_executed_eda_notebooks_and_editorial_integrity() -> None:
    for nb_path in (EDA_NB, BOOK_NB):
        assert nb_path.exists(), f"Missing EDA notebook: {nb_path}"
        nb = nbf.read(nb_path, as_version=4)
        nbf.validate(nb)

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 10
        png_count = 0
        for cell in code_cells:
            outputs = cell.get("outputs", [])
            assert outputs, f"Cell {cell.get('id')} in {nb_path.name} has no outputs"
            for out in outputs:
                assert out.get("output_type") != "error", f"Error in {nb_path.name} cell {cell.get('id')}: {out}"
                if "image/png" in out.get("data", {}):
                    png_count += 1
        assert png_count == 11, f"Expected 11 embedded PNG outputs in {nb_path.name}, got {png_count}"

        full_text = _collect_text(nb)
        low_text = full_text.lower()
        assert "notebook reconstruido" in low_text or "cuaderno reconstruido" in low_text
        for idx in range(1, 19):
            assert f"## {idx}." in full_text, f"Missing section {idx} in {nb_path.name}"
        for pat in FORBIDDEN_PATTERNS:
            assert pat not in low_text, f"Forbidden pattern {pat!r} found in {nb_path.name}"


def test_eda_notebook_generator_and_reproducible_figures(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("generar_notebook_eda", GEN_NB_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_nb = tmp_path / "eda_regen.ipynb"
    mod.build_eda_notebook([out_nb])
    nb = nbf.read(out_nb, as_version=4)
    nbf.validate(nb)

    expected_figs = (
        "eda_flujo_cohorte.png",
        "eda_mapa_plantas.png",
        "eda_cobertura_temporal.png",
        "eda_horas_y_anomalos.png",
        "eda_distribucion_fc.png",
        "eda_capacidad_ampliaciones.png",
        "eda_rendimiento_especifico.png",
        "eda_irradiacion_y_pronostico.png",
        "eda_estacionalidad.png",
        "eda_dependencia.png",
        "eda_clima.png",
    )
    for fig_name in expected_figs:
        assert (FIG_OUT_DIR / fig_name).exists(), f"Missing reproducible figure: {fig_name}"


def test_jupyter_book_toc_places_eda_before_methodology_and_evaluation() -> None:
    myst_txt = (ROOT / "book" / "myst.yml").read_text(encoding="utf-8")
    toc_txt = (ROOT / "book" / "_toc.yml").read_text(encoding="utf-8")
    for txt in (myst_txt, toc_txt):
        assert "02_analisis_exploratorio_datos" in txt
        assert txt.index("02_analisis_exploratorio_datos") < txt.index("03_benchmarks")
        assert txt.index("02_analisis_exploratorio_datos") < txt.index("05_modelo_original")
        assert txt.index("02_analisis_exploratorio_datos") < txt.index("06_validacion")
