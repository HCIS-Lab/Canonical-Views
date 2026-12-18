"""Figure 2. Recalculate all five panels from run-level observations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_paths import DATA, FIGURES, export_figure

WORKBOOK = DATA / "Source_Data_Figure_2.xlsx"
TYPES = ["Expanded", "Expanded-like", "Foreshortened", "Foreshortened-like", "Remainder"]
STYLES = {
    "Side views": ("#0072B2", "-", "o"),
    "Near-side views": ("#B86700", "--", "s"),
    "Expanded": ("#0072B2", "-", "o"),
    "Expanded-like": ("#964584", "--", "^"),
    "Foreshortened": ("#CB4B00", "-.", "s"),
    "Foreshortened-like": ("#448031", (0, (5, 1.8, 1, 1.8, 1, 1.8)), "D"),
    "Remainder": ("#494E58", "-", "x"),
    "Expanded family": ("#0072B2", "-", "o"),
    "Foreshortened family": ("#B34C05", "--", "s"),
}


def summaries():
    """All shares, including panel c, use every choice as the denominator."""
    main = pd.read_csv(DATA / "TEN_RUN_TRAJECTORIES.csv")
    tiny = pd.read_csv(DATA / "E20_E21_trajectories.csv")
    tiny = tiny[(tiny.suite == "E21") & (tiny.condition == "free")].copy()
    single = pd.read_excel(WORKBOOK, sheet_name="Run selections", engine="openpyxl")
    single = single[single.Condition == "Single-image"].rename(
        columns={"Epoch": "epoch", "Run ID": "seed"})
    assert single["Total choices"].eq(160 * 114).all()
    assert single[TYPES].sum(axis=1).eq(single["Total choices"]).all()
    single[TYPES] = single[TYPES].div(single["Total choices"], axis=0) * 100
    for frame, n in [(main, 10), (tiny, 5), (single, 5)]:
        assert frame.seed.nunique() == n and len(frame) == 100 * n
        assert not frame.duplicated(["seed", "epoch"]).any()
        assert set(frame.epoch) == set(range(1, 101))
    counts = pd.read_csv(DATA / "held_out_camera_counts.csv")
    total = counts["count"].sum()
    assert total == 160 * 114
    matched = counts[counts.camera_group.isin(["side", "near-side"])]
    assert matched["count"].sum() == 160 * 30
    available = counts.groupby("view_type")["count"].sum() * 100 / total
    result = []

    def add(panel, series, df, values, baseline):
        stats = df.assign(y=values).groupby("epoch").y.agg(["mean", "std", "count"])
        assert values.between(0, 100).all()
        stats["Panel"], stats["Series"], stats["Available (%)"] = panel, series, baseline
        result.append(stats.rename_axis("Epoch").reset_index())

    # The recorded column names predate the geometric labels used in Fig. 1a.
    for panel, df in [("a", main), ("b", tiny)]:
        add(panel, "Side views", df, df.planar_share_pct, 600 / 114)
        add(panel, "Near-side views", df, df.near_planar_share_pct, 2400 / 114)
    exp = main.expanded_share_pct + main.expanded_like_share_pct
    np.testing.assert_allclose(exp, main.expanded_family_share_pct)
    exp_pct = available.expanded + available["expanded-like"]
    # Every side or near-side image is in one of the two families. Exclude
    # foreshortened images from the other 84 positions only for panel c.
    short30 = main.planar_share_pct + main.near_planar_share_pct - exp
    add("c", "Expanded family", main, exp, exp_pct)
    add("c", "Foreshortened family", main, short30, 3000 / 114 - exp_pct)
    columns = [t.lower().replace("-", "_") + "_share_pct" for t in TYPES]
    np.testing.assert_allclose(main[columns].sum(axis=1), 100)
    for name, col in zip(TYPES, columns):
        add("d", name, main, main[col], available[name.lower()])
    add("e", "Expanded family", single, single.Expanded + single["Expanded-like"], exp_pct)
    add("e", "Foreshortened family", single, single.Foreshortened + single["Foreshortened-like"],
        available.foreshortened + available["foreshortened-like"])
    add("e", "Remainder", single, single.Remainder, available.remainder)
    return pd.concat(result, ignore_index=True).rename(columns={
        "mean": "Mean (%)", "std": "Sample SD (pp)", "count": "Runs"
    })[["Panel", "Series", "Epoch", "Runs", "Mean (%)", "Sample SD (pp)", "Available (%)"]]


def draw(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.7,
                         "axes.linewidth": .7, "legend.frameon": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.8, 7.55))
    titles = ["ResNet-18 · Multiview", "TinyViT · Multiview",
              "Expanded vs. foreshortened families", "Multiview · Five view types",
              "Single image · All 114 positions"]
    boxes = [(.087,.754,.392,.178), (.593,.754,.392,.178),
             (.087,.421,.392,.178), (.593,.421,.392,.178),
             (.087,.073,.587,.178)]
    for panel, title, box, high in zip("abcde", titles, boxes, [75,75,100,100,100]):
        ax = fig.add_axes(box)
        fig.text(box[0]-.074, box[1]+.202, panel, fontweight="bold")
        ax.set_title(title, loc="left", pad=12, weight="bold", color="#192e40",
                     fontsize=9.3 if panel == "c" else 10.4)
        for name, values in data[data.Panel == panel].groupby("Series", sort=False):
            color, ls, marker = STYLES[name]
            x, mean, sd = values[["Epoch", "Mean (%)", "Sample SD (pp)"]].values.T
            ax.fill_between(x, mean-sd, mean+sd, color=color, lw=0, alpha=.12)
            ax.axhline(values["Available (%)"].iloc[0], ls=(0,(1,2.2)), lw=1.05, color=color)
            ax.plot(x, mean, color=color, lw=1.45, ls=ls, label="Oblique" if name == "Remainder" else name, marker=marker,
                    ms=3.1, markevery=(9,10), mfc="white", mew=.8)
        ax.set(xlabel="Training epoch", ylabel="All choices (%)" if panel == "c" else "Choices (%)", xlim=(.2,101),
               ylim=(0,high), xticks=[1,25,50,75,100], yticks=range(0,high+1,25))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=2.5, pad=2)
        if panel == "e":
            ax.legend(loc="center left", bbox_to_anchor=(1.03,.5), labelspacing=1.0)
        else:
            ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.29),
                      fontsize=8.2, handlelength=2.0, handletextpad=.5,
                      borderaxespad=0, columnspacing=1.25, labelspacing=.24)
    export_figure(fig, FIGURES, "figure_2")
    plt.close(fig)


if __name__ == "__main__":
    calculated = summaries()
    archived = pd.read_excel(WORKBOOK, sheet_name="Plotted values", engine="openpyxl")
    pd.testing.assert_frame_equal(calculated, archived, check_dtype=False, rtol=1e-10, atol=1e-10)
    draw(calculated)
