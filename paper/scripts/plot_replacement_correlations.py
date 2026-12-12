"""Reproduce the replacement diagnostic for Supplementary Data 1, record 44."""
import string
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_paths import DATA as D, DIAGNOSTICS as O, export_figure

O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def tag(axis, letter):
    axis.text(
        -0.13,
        1.09,
        letter,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
    )


def save(fig, name):
    fig.text(
        0.5,
        1.065,
        "All-camera learning rule (Methods)",
        ha="center",
        fontsize=9,
        color="#444",
    )
    export_figure(fig, O, name)
    plt.close(fig)


current = "record_44_replacement_correlations"
co = pd.read_csv(D / "replacement_correlations.csv")
co = co[
    (co.scope == "epoch")
    & (co.cue_basis == "selected_minus_replacement")
    & (co.method == "spearman")
]
fig, axes = plt.subplots(2, 1, figsize=(8, 4.2))
for j, obj in enumerate(["correct_logit", "prediction_margin"]):
    ax = axes[j]
    tag(ax, string.ascii_lowercase[j])
    z = (
        co[co.objective == obj]
        .pivot(index="feature", columns="epoch", values="correlation")
        .reindex(["ellipse_aspect_ratio", "bilateral_symmetry", "edge_entropy"])
    )
    ax.imshow(z, vmin=-0.2, vmax=0.2, cmap="RdBu_r", aspect="auto")
    ax.set_yticks(
        range(3),
        ["Ellipse aspect ratio", "Bilateral symmetry", "Edge-orientation entropy"],
    )
    ax.set_xticks(range(10), range(10, 101, 10))
    ax.set_title(["Correct-category score", "Gap between highest scores"][j])
    ax.set_xlabel("Source-selection epoch")
    for y in range(3):
        for x in range(10):
            ax.text(
                x,
                y,
                f"{z.iloc[y,x]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(z.iloc[y, x]) > 0.14 else "black",
            )
fig.tight_layout(h_pad=1.5)
save(fig, current)
