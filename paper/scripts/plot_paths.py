"""Shared locations for figure inputs, generated files and the original exporter."""
from pathlib import Path
import sys

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "source_data"
FIGURES = PAPER / "figures" / "current"
DIAGNOSTICS = PAPER / "figures" / "diagnostics"
FIGURES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PAPER.parent / "MVSelect-main"))
from paper_figure_export import export_figure
