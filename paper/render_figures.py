"""Render the paper's 11 figures, optionally including two archive diagnostics."""
import argparse
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
# Each pair names the output stem and the script that draws it, in reading order.
FIGURES = (
    ("figure_1", "plot_figure_1"),
    ("figure_2", "plot_figure_2"),
    ("figure_3", "plot_figure_3"),
    ("figure_4", "plot_figure_4"),
    ("extended_data_1", "plot_replacement_scores"),
    ("extended_data_2", "plot_replacement_probabilities"),
    ("extended_data_3", "plot_selection_learning"),
    ("extended_data_4", "plot_view_choices"),
    ("supplementary_1", "plot_training_views"),
    ("supplementary_2", "plot_mochi"),
    ("supplementary_3", "plot_exchanged_sets"),
)
DIAGNOSTICS = (
    ("record_44_replacement_correlations", "plot_replacement_correlations"),
    ("record_45_added_views", "plot_added_views"),
)


def render(items, folder, layout_python=None):
    output = PAPER / "figures" / folder
    for stem, script in items:
        print(f"Rendering {stem} with {script}.py", flush=True)
        files = [output / f"{stem}.{ext}" for ext in ("png", "pdf")]
        before = {p: p.stat().st_mtime_ns for p in files if p.exists()}
        python = sys.executable
        if layout_python and stem in {"figure_4", "supplementary_2"}:
            python = layout_python
        subprocess.run([python, str(PAPER / "scripts" / f"{script}.py")], check=True)
        for path in files:
            if (
                not path.is_file()
                or not path.stat().st_size
                or path.stat().st_mtime_ns == before.get(path)
            ):
                raise RuntimeError(f"{script}.py did not regenerate {path.name}")
    print(f"Wrote {len(items)} figures to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="also draw Supplementary Data 1 records 44 and 45 in a separate directory",
    )
    parser.add_argument(
        "--layout-python",
        help="optional Python executable with Matplotlib 3.11.2 for the original layout of Fig. 4 and Supplementary Fig. 2",
    )
    args = parser.parse_args()
    render(FIGURES, "current", args.layout_python)
    if args.include_diagnostics:
        render(DIAGNOSTICS, "diagnostics")


if __name__ == "__main__":
    main()
