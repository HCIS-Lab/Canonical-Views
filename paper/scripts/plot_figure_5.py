"""Reproduce Figure 5 and Supplementary Figure 5 from archived test outcomes."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "source_data/Source_Data_Figure_5.xlsx"
CONDITIONS = ["early", "late_cluster", "late_spread"]
ROWS = ["New to categories", "Prior category training", "Difference between gains"]


def contrasts(observations):
    """Keep each training source, classifier initialization and test object paired."""
    objs = observations[["class_idx", "object_id"]].drop_duplicates().sort_values(["class_idx", "object_id"])
    assert len(objs) == 96 and (objs.groupby("class_idx").size() == 3).all()
    idx = pd.MultiIndex.from_product([range(5), range(3), objs.object_id],
                                     names=["source_seed", "recipient_seed", "object_id"])
    scores = observations.pivot(index=idx.names, columns=["stage","condition"], values="accuracy_pct").loc[idx]
    assert scores.shape == (1440, 8) and scores.notna().all().all()
    rng = np.random.default_rng(20260916)
    n = 20000
    sr = rng.integers(5, size=(n,5))
    ri = rng.integers(3, size=(n,3))
    ob = (3*np.arange(32)[None,:,None] + rng.integers(3, size=(n,32,3))).reshape(n,96)
    out = []
    for condition in CONDITIONS:
        gains = [(scores[stage,condition]-scores[stage,"late"]).to_numpy().reshape(5,3,96) for stage in (0,30)]
        for group, cell in zip(ROWS, [*gains, gains[0]-gains[1]]):
            boot = np.empty(n)
            for start in range(0,n,500):
                ix = slice(start,start+500)
                boot[ix] = cell[sr[ix,:,None,None],ri[ix,None,:,None],ob[ix,None,None,:]].mean(axis=(1,2,3))
            lo, hi = np.quantile(boot,[.025,.975])
            out.append((condition,group,cell.mean(),lo,hi))
    return pd.DataFrame(out,columns=["training_set_in_place_of_late","comparison","estimate_pp","lower95_pp","upper95_pp"])


def plot(data):
    """The main and supplementary figures use the same axes and paired estimates."""
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "pdf.fonttype":42, "svg.fonttype":"none"})
    styles = {"early": ("#273f53", "o", 0, "Early selections"),
              "late_cluster": ("#346b91", "o", 0.11, "Closely spaced views"),
              "late_spread": ("#ab5528", "s", -0.11, "Widely spaced views")}
    for name, conditions, axis_label in [
        ("figure_5", ["early"], "Accuracy with early minus late selections (percentage points)"),
        ("supplementary_5", ["late_cluster", "late_spread"],
         "Accuracy with replacements minus late selections (percentage points)"),
    ]:
        fig, ax = plt.subplots(figsize=(6.55, 2.88))
        fig.subplots_adjust(left=.302, right=.97, top=.80 if len(conditions)>1 else .93, bottom=.25)
        ax.axvline(0, color="#7a7a7a", lw=.9, zorder=1)
        ax.axhline(.48, color="#cbcbcb", lw=.75)
        for condition in conditions:
            rows = data[data.training_set_in_place_of_late == condition].set_index("comparison").loc[ROWS]
            mean = rows.estimate_pp.to_numpy()
            errors = [mean-rows.lower95_pp.to_numpy(), rows.upper95_pp.to_numpy()-mean]
            color, marker, offset, label = styles[condition]
            ax.errorbar(mean, np.array([2.,1.,0.])+offset, xerr=errors, fmt=marker,
                        color=color, lw=1.4, markersize=5, capsize=3, label=label, zorder=3)
        ax.set(xlim=(-5.5,10.5), ylim=(-.48,2.48), xticks=[-5,0,5,10],
               yticks=[2,1,0], yticklabels=["Beginners", "Prior category training",
               "Gain for beginners minus\ngain after prior training"])
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        if len(conditions)>1:
            ax.legend(loc="lower center", bbox_to_anchor=(.48,1.06), ncol=2, frameon=False,
                      fontsize=9, handlelength=1, columnspacing=1.3)
        fig.text(.5,.065,axis_label,ha="center",fontsize=10)
        for ext in ["png","svg","pdf"]:
            fig.savefig(HERE.parent/"figures"/(name+"."+ext), dpi=380, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    (HERE.parent / "figures").mkdir(exist_ok=True)
    calculated = contrasts(pd.read_excel(BOOK,sheet_name="Paired test outcomes"))
    saved = pd.read_excel(BOOK,sheet_name="Figure 5 plotted values")
    assert calculated.iloc[:,:2].equals(saved.iloc[:,:2])
    np.testing.assert_allclose(calculated.iloc[:,2:],saved.iloc[:,2:],atol=1e-10)
    plot(calculated)
