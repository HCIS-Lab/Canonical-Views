"""Render Supplementary Fig. 4 from the archived measurements."""
from plot_paths import DATA
from supplementary_style import title, save, TYPE_KEYS, TYPES, RUN_SHAPES
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def probability_changes():
    summary = pd.read_csv(DATA / "replacement_probability_summary.csv")
    runs = pd.read_csv(DATA / "replacement_probability_by_model.csv")
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.1))
    fig.subplots_adjust(left=0.172, right=0.982, bottom=0.098, top=0.944, hspace=0.49)
    for ax, measure, heading, letter in zip(
        axes,
        ["probability_difference", "correctness_difference"],
        ["Correct-category probability", "Recognition accuracy"],
        "ab",
    ):
        for row, kind in enumerate(TYPE_KEYS):
            vals = (
                runs.loc[(runs.family == kind) & (runs.metric == measure)]
                .sort_values("model_index")
                .value.to_numpy()
                * 100
            )
            est = summary.loc[
                (summary.family == kind) & (summary.metric == measure)
            ].iloc[0]
            mean, lo, hi = 100 * est[["mean", "ci95_low", "ci95_high"]].to_numpy(
                dtype=float
            )
            assert len(vals) == 5 and np.isclose(vals.mean(), mean)
            for j, val in enumerate(vals):
                ax.plot(
                    val,
                    row - 0.165 + (j - 2) * 0.052,
                    marker=RUN_SHAPES[j],
                    ms=3.7,
                    color="#626262",
                    ls="none",
                )
            ax.errorbar(
                mean,
                row + 0.215,
                xerr=[[mean - lo], [hi - mean]],
                fmt="D",
                ms=4,
                color="#0072B2",
                lw=1.15,
                capsize=2.3,
            )
        ax.set_yticks(range(5), [*TYPES[:4], "Oblique"])
        ax.axvline(0, ls=":", color="#666666", lw=1, zorder=0)
        ax.set_ylim(4.53, -0.49)
        ax.set_xlim(-2.08, 3.28)
        ax.set_xticks([-2, -1, 0, 1, 2, 3])
        ax.set_xlabel("Selected minus replacement (percentage points)")
        title(ax, letter, heading)
    save(fig, 4)


if __name__ == "__main__":
    probability_changes()
