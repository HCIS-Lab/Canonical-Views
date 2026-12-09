"""Render all main, Extended Data and supplementary figures from their source data."""
from pathlib import Path
import subprocess
import sys

SCRIPTS = (
    "plot_figure_1", "plot_figure_2", "plot_figure_3", "plot_figure_4",
    "plot_figure_5", "plot_replacement_scores", "plot_replacement_probabilities",
    "plot_selection_learning", "plot_view_choices", "plot_exchanged_sets",
    "plot_added_views", "plot_mochi",
)


def main():
    folder = Path(__file__).resolve().parent / "scripts"
    for script in SCRIPTS:
        print(f"Rendering with {script}.py", flush=True)
        subprocess.run([sys.executable, str(folder / f"{script}.py")], check=True)


if __name__ == "__main__":
    main()
