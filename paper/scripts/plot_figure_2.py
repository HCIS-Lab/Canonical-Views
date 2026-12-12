#!/usr/bin/env python3
"""Rebuild Figure 2 from its companion workbook.

Run python plot_figure_2.py from any directory. Optional arguments are
--workbook FILE and --out-dir DIRECTORY. Requires Python 3.9 or later,
matplotlib, numpy, pandas and openpyxl.
"""
import argparse
from pathlib import Path
from plot_paths import FIGURES
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FAMILIES = {
    "Expanded family": ("#0072B2", "-", "o"),
    "Foreshortened family": ("#AF5100", "--", "s"),
    "Remainder": ("#535866", "-.", "^"),
}
CHECKPOINTS = list(range(1, 101))
STRAIGHT = "Multiview straight-on"
BOUND = "Single-image upper bound"


def load_curves(source):
    sheets = pd.read_excel(source, sheet_name=None, engine="openpyxl")
    runs = sheets["Run selections"]
    direct = sheets["Straight-on counts"]
    availability = sheets["Availability"].set_index("Group")["Plotted reference (%)"]
    counts = ["Expanded", "Expanded-like", "Foreshortened", "Foreshortened-like", "Remainder"]
    if not runs[counts].sum(axis=1).eq(runs["Total choices"]).all():
        raise ValueError("Type counts must sum to the number of choices.")
    summaries = {}

    def summarize(panel, series, frame, numerator):
        values = frame.assign(share=100 * numerator / frame["Total choices"])
        grouped = values.groupby("Epoch").share.agg(["mean", "std", "count"])
        if not grouped["count"].eq(5).all():
            raise ValueError(f"Expected five run values per epoch in {series}.")
        summaries[panel, series] = grouped

    for condition in ["Multiview", "Single-image"]:
        frame = runs[runs.Condition == condition]
        expected_total = 91200 if condition == "Multiview" else 18240
        if (frame.duplicated(["Run ID", "Epoch"]).any()
                or not frame.groupby("Run ID").size().eq(100).all()
                or frame["Run ID"].nunique() != 5 or set(frame.Epoch) != set(range(1, 101))
                or not frame["Total choices"].eq(expected_total).all()):
            raise ValueError(f"Incomplete or duplicated observations for {condition}.")
        if condition == "Single-image":
            summarize("a", "Expanded family", frame, frame.Expanded + frame["Expanded-like"])
            summarize("a", "Foreshortened family", frame, frame.Foreshortened + frame["Foreshortened-like"])
            summarize("a", "Remainder", frame, frame.Remainder)
            summarize("b", BOUND, frame, frame.Expanded + frame.Foreshortened)
    if (sorted(direct.Epoch.unique()) != CHECKPOINTS or direct.duplicated(["Run ID", "Epoch"]).any()
            or set(direct["Run ID"]) != set(runs.loc[runs.Condition == "Multiview", "Run ID"])
            or not direct["Total choices"].eq(91200).all()):
        raise ValueError("Unexpected multiview straight-on observations.")
    summarize("b", STRAIGHT, direct, direct["Straight-on"])

    archived = sheets["Plotted values"].set_index(["Panel", "Series", "Epoch"]).sort_index()
    computed = pd.concat(summaries, names=["Panel", "Series"]).sort_index()
    if not computed.index.equals(archived.index):
        raise ValueError("Run data and plotted values cover different observations.")
    np.testing.assert_allclose(computed[["mean", "std", "count"]],
                               archived[["Mean (%)", "Sample SD (pp)", "Runs"]],
                               atol=1e-10, rtol=0)
    return summaries, availability


def band(ax, points, color):
    x = points.index.to_numpy()
    center, sd = points["mean"].to_numpy(), points["std"].to_numpy()
    ax.fill_between(x, center - sd, center + sd, color=color, alpha=0.14,
                    linewidth=0, zorder=1)


def axis_labels(ax, panel, title):
    ax.set_title(title, loc="left", pad=8, fontsize=10.5, weight="semibold")
    ax.annotate(panel, xy=(0, 1), xycoords="axes fraction", xytext=(-30, 8),
                textcoords="offset points", ha="left", va="baseline", weight="bold",
                fontsize=13, annotation_clip=False)
    ax.set_xlabel("Training epoch", labelpad=3)
    ax.set_xlim(-0.7, 101.7)
    ax.set_xticks([1, 25, 50, 75, 100])
    ax.tick_params(direction="out", length=3, width=0.7, pad=3)
    ax.spines[["right", "top"]].set_visible(False)


def make_figure(curves, available):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.linewidth": 0.7,
        "axes.labelcolor": "#20252A", "xtick.color": "#30353B", "ytick.color": "#30353B",
        "legend.fontsize": 8.2, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(6.70, 5.70))
    grid = fig.add_gridspec(2, 1, left=0.105, right=0.983, bottom=0.14, top=0.928,
                            height_ratios=[1.0, 1.0], hspace=0.96)
    family_ax = fig.add_subplot(grid[0])
    straight_ax = fig.add_subplot(grid[1])
    axis_labels(family_ax, "a", "View families in single-image recognition")
    axis_labels(straight_ax, "b", "Straight-on choices in single-image and multiview recognition")
    for ax in [family_ax, straight_ax]:
        ax.set_ylabel("Selected views (%)", labelpad=3)
    family_handles = []
    family_ax.set_ylim(0, 100)
    family_ax.set_yticks(range(0, 101, 20))
    for name, (color, style, marker) in FAMILIES.items():
        points = curves["a", name]
        band(family_ax, points, color)
        family_ax.axhline(available[name], color=color, linewidth=1.05,
                          linestyle=(0, (0.7, 1.65)), dash_capstyle="round", zorder=2)
        line, = family_ax.plot(points.index, points["mean"], color=color, linestyle=style,
                               marker=marker, markevery=[9, 29, 49, 69, 99], ms=3.2,
                               mfc="white", mew=0.85, lw=1.45, zorder=3)
        family_handles.append(line)
    fig.legend(family_handles, [f"{n} ({available[n]:.2f}%)" for n in FAMILIES],
               loc="center", bbox_to_anchor=(0.52, 0.550), ncol=3,
               columnspacing=1.5, handletextpad=0.5, handlelength=2.5)
    fig.text(0.52, 0.515, "Dotted lines show candidate availability (in parentheses).",
             ha="center", va="center", fontsize=8, color="#414750")

    ax = straight_ax
    bound = curves["b", BOUND]
    band(ax, bound, "#B45A12")
    upper, = ax.plot(bound.index, bound["mean"], color="#AF5100", linestyle="--",
                     lw=1.6, zorder=3)
    baseline = ax.axhline(available["Straight-on"], color="#434950",
                          lw=1.2, ls=(0, (1, 2.2)), dash_capstyle="round", zorder=2)
    points = curves["b", STRAIGHT]
    band(ax, points, "#006DA3")
    observed, = ax.plot(points.index, points["mean"], color="#006DA3", lw=1.6,
                        marker="o", mfc="white", ms=4, mew=1, markevery=(9, 10), zorder=4)
    ax.set_ylim(0, 40)
    ax.set_yticks([0, 10, 20, 30, 40])
    fig.legend([observed, upper, baseline],
               ["Multiview", "Single-image upper bound",
                f"Availability ({available['Straight-on']:.2f}%)"],
               loc="center", bbox_to_anchor=(0.52, 0.059), ncol=3,
               columnspacing=1.45, handletextpad=0.5, handlelength=2.3)
    fig.text(0.52, 0.020, "Shading shows ±1 sample s.d. across five runs per setting.",
             ha="center", va="center", fontsize=8, color="#414750")
    return fig


def require_matplotlib_panel_alignment(fig):
    """Check that the stacked panels use equal plotting widths and heights."""
    fig.canvas.draw()
    upper, lower = [ax.get_window_extent() for ax in fig.axes]
    left, right, height = upper.x0 - lower.x0, upper.x1 - lower.x1, upper.height - lower.height
    tolerance = 1.5 * fig.dpi / 72
    if max(abs(left), abs(right), abs(height)) > tolerance:
        raise ValueError("The stacked panels must have aligned sides and equal heights.")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=here.parent / "source_data/Source_Data_Figure_2.xlsx")
    parser.add_argument("--out-dir", type=Path, default=FIGURES)
    parser.add_argument("--svg", action="store_true", help="Also write an editable SVG.")
    args = parser.parse_args()
    fig = make_figure(*load_curves(args.workbook))
    require_matplotlib_panel_alignment(fig)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "figure_2.png", dpi=500)
    fig.savefig(args.out_dir / "figure_2.pdf", metadata={"Title": "Figure 2 · Single-image and multiview selection"})
    if args.svg:
        fig.savefig(args.out_dir / "figure_2.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
