"""Shared plot styles and label checks for Extended Data Figs. 1 to 3."""
from plot_paths import FIGURES
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPES = [
    "Expanded",
    "Expanded-like",
    "Foreshortened",
    "Foreshortened-like",
    "Remainder",
]
TYPE_KEYS = [
    "expanded",
    "expanded_like",
    "foreshortened",
    "foreshortened_like",
    "remainder",
]
COLORS = ["#0072B2", "#AA3377", "#D55E00", "#9B7800", "#565656"]
POINTS = ["o", "^", "s", "D", "x"]
RUN_SHAPES = ["o", "s", "^", "D", "v"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    }
)


def title(ax, letter, words):
    ax.set_title(words, loc="left", pad=7)
    panel_pos = ax.get_position()
    left = 0.017 if panel_pos.x0 < 0.4 else panel_pos.x0 - 0.069
    ax.annotate(
        letter,
        xy=(left, panel_pos.y1),
        xycoords="figure fraction",
        xytext=(0, 6),
        textcoords="offset points",
        weight="bold",
        fontsize=11,
    )


def save(fig, number):
    # Keep the same physical page box for PDF and 400 dpi PNG.
    fig.canvas.draw()
    for label in fig.findobj(matplotlib.text.Text):
        if not label.get_text() or not label.get_visible():
            continue
        box = label.get_window_extent(fig.canvas.get_renderer())
        if box.width > 0 and box.height > 0:
            assert (
                box.x0 >= -0.8
                and box.x1 <= fig.bbox.width + 0.8
                and box.y0 >= -0.8
                and box.y1 <= fig.bbox.height + 0.8
            ), (number, label.get_text(), box)
    for extension in ["png", "pdf"]:
        fig.savefig(FIGURES / f"extended_data_{number}.{extension}", dpi=400)
    plt.close(fig)
