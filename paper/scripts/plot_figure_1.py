"""Figure 1. Geometry of five views and feedback during recognition learning."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path
from PIL import Image

from plot_paths import DATA, FIGURES, export_figure


def main():
    folder = DATA / "object_examples"
    source = json.loads((folder / "object_examples.json").read_text())
    views = source["views"]
    assert [v["name"] for v in views] == [
        "Expanded", "Expanded-like", "Foreshortened", "Foreshortened-like", "Remainder"
    ]
    bounds = source["display_viewport"]["pixel_bounds"]
    images = [Image.open(folder / v["file"]).convert("RGB").crop(bounds) for v in views]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.35, 3.55))
    ink, blue = "#182f40", "#00699c"
    fig.text(.012, .935, "a", fontsize=13, weight="bold")
    fig.text(.055, .935, "Two ways to describe the same view", fontsize=10.5,
             color=ink, weight="bold")
    for y, label in [(.83, "Bounding-box\nview"), (.555, "Major-axis\nexposure")]:
        fig.text(.015, y, label, va="center", weight="bold", color=ink)
    for j, view in enumerate(views):
        x = .21 + j * .171
        fig.text(x, .83, view["bounding_box_view"], ha="center", va="center")
        panel = fig.add_axes([x - .072, .605, .144, .19])
        panel.imshow(images[j], interpolation="none")
        panel.axis("off")
        fig.text(x, .555, "Oblique" if view["name"] == "Remainder" else view["name"], ha="center", va="center")
    # Group the first four examples exactly as in the two curves of Fig. 2c.
    for x, label, color in [(.2955, "Expanded family", "#0072B2"),
                            (.6375, "Foreshortened family", "#B34C05")]:
        fig.add_artist(plt.Line2D([x - .154, x + .154], [.512, .512], color=color, lw=.9))
        fig.text(x, .472, label, ha="center", va="center", weight="bold", color=color)
    fig.add_artist(plt.Line2D([.01, .985], [.415, .415], color="#c4cfd5", lw=.7))
    fig.text(.012, .377, "b", fontsize=13, weight="bold")
    ax = fig.add_axes([.05, .01, .935, .425])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for x, width, label in [(.013, .24, "Choose five views\nafter the initial image"),
                            (.696, .29, "Combine all six views\nand predict the category")]:
        ax.add_patch(FancyBboxPatch((x, .41), width, .38, boxstyle="round,pad=.01,rounding_size=.025",
                                    fc="#eff5f8", ec="#7696aa", lw=.85))
        ax.text(x+width/2, .60, label, ha="center", va="center", color=ink, fontsize=9)
    ax.text(.474, .855, "Examples of selected views", ha="center", color=ink, weight="bold")
    for i, j in enumerate([0, 2, 4]):
        thumb = ax.inset_axes([.295 + i * .12, .414, .115, .39])
        thumb.imshow(images[j], interpolation="none")
        thumb.axis("off")
    for start, stop in [(.265, .307), (.641, .686)]:
        ax.add_patch(FancyArrowPatch((start, .6), (stop, .6), arrowstyle="-|>",
                                     mutation_scale=11, lw=1, color=ink))
    loop = Path([(.84, .38), (.84, .235), (.133, .235), (.133, .39)])
    ax.add_patch(FancyArrowPatch(path=loop, arrowstyle="-|>", mutation_scale=12, color=blue, lw=1.4))
    ax.text(.486, .067, "Improvements in recognition reward the choice of views",
            ha="center", color=blue, fontsize=8.8)
    export_figure(fig, FIGURES, "figure_1")
    plt.close(fig)


if __name__ == "__main__":
    main()
