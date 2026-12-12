"""Render Extended Data Fig. 3 from the archived measurements."""
from plot_paths import DATA
from extended_data_style import title, save
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def learning_curves():
    curves = pd.read_csv(DATA / "e18_source_learning_curves.csv")
    scores = pd.read_csv(DATA / "e18_source_recognizer_scores.csv")
    keys = [
        "early",
        "late",
        "late_spread",
        "late_cluster",
        "random_fixed",
        "random_resampled",
    ]
    names = [
        "Early (epoch 10)",
        "Late (epoch 100)",
        "Wider spacing",
        "Closer spacing",
        "Fixed random views",
        "Resampled random views",
    ]
    colors = ["#0072B2", "#C55700", "#842653", "#AB578C", "#6A6A6A", "#242424"]
    styles = ["-", "--", "-.", ":", "--", "-"]
    markers = ["o", "s", "^", "D", "P", "X"]
    fig = plt.figure(figsize=(6.5, 5.48))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.105,
        right=0.978,
        top=0.942,
        bottom=0.108,
        hspace=0.58,
        wspace=0.31,
        height_ratios=[1, 0.33, 1],
    )
    top = [fig.add_subplot(grid[0, i]) for i in range(2)]
    bottom = [fig.add_subplot(grid[2, i]) for i in range(2)]
    key_area = fig.add_subplot(grid[1, :])
    key_area.set_axis_off()
    for i, stage in enumerate([0, 30]):
        ax = top[i]
        for c, key in enumerate(keys):
            part = curves[(curves.stage == stage) & (curves.condition == key)]
            assert part.groupby("epoch").size().eq(5).all()
            avg = part.groupby("epoch").accuracy_pct.mean()
            ax.plot(
                avg.index,
                avg,
                color=colors[c],
                ls=styles[c],
                marker=markers[c],
                lw=1.3,
                ms=2.7,
                label=names[c],
            )
        limits = (0, 75) if stage == 0 else (55, 75)
        assert (
            curves[curves.stage == stage]
            .groupby(["epoch", "condition"])
            .accuracy_pct.mean()
            .between(*limits)
            .all()
        )
        ax.set(
            xlim=(-1, 101),
            ylim=limits,
            xticks=range(0, 101, 20),
            xlabel="Epochs on assigned views",
            ylabel="Test accuracy (%)",
        )
        ax.set_yticks([0, 20, 40, 60] if stage == 0 else [55, 60, 65, 70, 75])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.55)
        title(
            ax, "ab"[i], ["New to the categories", "After prior category training"][i]
        )
    legend = key_area.legend(
        *top[0].get_legend_handles_labels(),
        loc="center",
        ncol=3,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.65,
        handletextpad=0.6,
        fontsize=7.5,
    )
    for i, epoch in enumerate([10, 100]):
        ax = bottom[i]
        part = (
            scores[scores.source_epoch == epoch]
            .groupby(["source_seed", "condition"])
            .accuracy_pct.mean()
            .unstack()[keys[:4]]
        )
        assert list(part.index) == list(range(5))
        for _, row in part.iterrows():
            ax.plot(range(4), row.to_numpy(), color="#B3B3B3", lw=0.85, zorder=1)
        for c, key in enumerate(keys[:4]):
            ax.scatter(
                np.repeat(c, 5),
                part[key],
                marker=markers[c],
                color=colors[c],
                s=16,
                zorder=2,
            )
        ax.set(ylim=(45, 92), xlim=(-0.16, 3.16), ylabel="Recognition accuracy (%)")
        ax.set_yticks([50, 60, 70, 80, 90])
        ax.set_xticks(range(4), ["Early", "Late", "Wider", "Closer"])
        title(ax, "cd"[i], f"Active model at epoch {epoch}")
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    for ax in top + bottom:
        assert not box.overlaps(
            ax.get_tightbbox(fig.canvas.get_renderer())
        ), "Legend touches a panel or label"
    save(fig, 3)


if __name__ == "__main__":
    learning_curves()
