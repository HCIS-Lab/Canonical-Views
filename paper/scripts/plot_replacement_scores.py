"""Render Supplementary Fig. 3 from the archived measurements."""
from plot_paths import DATA
from supplementary_style import title, save, TYPES, COLORS, POINTS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize


def score_changes():
    data = pd.read_csv(DATA / "replacement_runs.csv")
    fig = plt.figure(figsize=(6.5, 6.05))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.172,
        right=0.977,
        bottom=0.086,
        top=0.953,
        wspace=0.18,
        hspace=0.69,
        height_ratios=[1, 1, 1.27],
    )
    for col, (measure, heading) in enumerate(
        [
            ("delta_replace_correct_logit", "Correct-category score"),
            ("delta_replace_prediction_margin", "Gap between top two scores"),
        ]
    ):
        ax = fig.add_subplot(grid[col, :])
        mat = data.pivot_table(
            index="view_family", columns="epoch", values=measure
        ).loc[TYPES]
        norm = Normalize(-0.6, 0.6, clip=True)
        cmap = plt.get_cmap("RdBu_r")
        ax.imshow(mat.values, aspect="auto", cmap=cmap, norm=norm)
        ax.set_yticks(range(5), [*TYPES[:4], "Oblique"])
        ax.set_xticks(range(10), mat.columns)
        ax.set_xlabel("Epoch when views were selected")
        ax.tick_params(length=2, pad=2)
        title(ax, "ab"[col], heading)
        for (row, x), value in np.ndenumerate(mat.values):
            rgb = np.array(cmap(norm(value))[:3])
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            luminance = np.dot(linear, [0.2126, 0.7152, 0.0722])
            value_label = f"{value:.2f}".replace("-", "−")
            ax.text(
                x,
                row,
                value_label,
                ha="center",
                va="center",
                fontsize=7.8,
                color="white" if luminance < 0.179 else "#111111",
            )
        ax = fig.add_subplot(grid[2, col])
        ax.axvline(0, color="#888888", lw=0.7, zorder=0)
        for row, kind in enumerate(TYPES):
            values = data.loc[
                (data.view_family == kind) & (data.epoch == 100), measure
            ].to_numpy()
            assert len(values) == 5
            ax.scatter(
                values,
                row + np.linspace(-0.25, -0.055, 5),
                s=12,
                c=COLORS[row],
                marker=POINTS[row],
                zorder=2,
            )
            ax.errorbar(
                values.mean(),
                row + 0.195,
                xerr=values.std(ddof=1),
                fmt="D",
                ms=3.4,
                mfc="white",
                mec="black",
                ecolor="black",
                capsize=2.3,
                lw=1,
                zorder=3,
            )
        ax.set_yticks(range(5), [*TYPES[:4], "Oblique"] if col == 0 else [""] * 5)
        ax.set_ylim(4.55, -0.55)
        ax.set_xlim(-0.29, 0.88)
        ax.set_xticks([-0.25, 0, 0.25, 0.50, 0.75])
        ax.set_xlabel("Selected minus replacement")
        title(ax, "cd"[col], ["Score at epoch 100", "Score gap at epoch 100"][col])
    save(fig, 3)


if __name__ == "__main__":
    score_changes()
