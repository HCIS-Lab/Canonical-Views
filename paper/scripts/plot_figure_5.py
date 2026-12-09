"""Reproduce the planned loss comparison and the exploratory accuracy comparisons in Figure 5."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "source_data/Source_Data_Figure_5.xlsx"
CONDITIONS = ["early", "late_cluster", "late_spread"]
ROWS = ["New to categories", "Prior category training", "Difference between gains"]


def contrasts(observations, conditions=CONDITIONS, measure="accuracy_pct"):
    """Keep each training source, classifier initialization and test object paired."""
    objs = observations[["class_idx", "object_id"]].drop_duplicates().sort_values(["class_idx", "object_id"])
    assert len(objs) == 96 and (objs.groupby("class_idx").size() == 3).all()
    idx = pd.MultiIndex.from_product([range(5), range(3), objs.object_id],
                                     names=["source_seed", "recipient_seed", "object_id"])
    scores = observations.pivot(index=idx.names, columns=["stage","condition"], values=measure).loc[idx]
    assert scores.shape == (1440, 2*(len(conditions)+1)) and scores.notna().all().all()
    if measure == "loss":
        scores = -scores  # A lower loss is a gain.
    rng = np.random.default_rng(20260916)
    n = 20000
    sr = rng.integers(5, size=(n,5))
    ri = rng.integers(3, size=(n,3))
    ob = (3*np.arange(32)[None,:,None] + rng.integers(3, size=(n,32,3))).reshape(n,96)
    out = []
    for condition in conditions:
        gains = [(scores[stage,condition]-scores[stage,"late"]).to_numpy().reshape(5,3,96) for stage in (0,30)]
        for group, cell in zip(ROWS, [*gains, gains[0]-gains[1]]):
            boot = np.empty(n)
            for start in range(0,n,500):
                ix = slice(start,start+500)
                boot[ix] = cell[sr[ix,:,None,None],ri[ix,None,:,None],ob[ix,None,None,:]].mean(axis=(1,2,3))
            lo, hi = np.quantile(boot,[.025,.975])
            out.append((condition,group,cell.mean(),lo,hi))
    return pd.DataFrame(out,columns=["training_set_in_place_of_late","comparison","estimate_pp","lower95_pp","upper95_pp"])


def plot(data, planned):
    """Each column has its own scale. The three rows compare the same learner stages."""
    assert list(planned.comparison.astype(str)) == ["0", "30", "interaction"]
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
    fig.subplots_adjust(left=.192, right=.982, bottom=.26, top=.73, wspace=.30)
    def points(ax, values, lo, hi, offset=0, color="#244761", marker="o", label=None):
        ax.errorbar(values, np.array([2.,1.,0.])+offset, xerr=[values-lo,hi-values],
                    fmt=marker, lw=1.25, ms=4, color=color, capsize=2.5, label=label)
    points(axes[0],planned.estimate,planned.lower95,planned.upper95)
    for i, key, offset, color, marker, label in [
        (1,"early",0,"#244761","o","Early choices"),
        (2,"late_cluster",.12,"#346b91","o","Close"),
        (2,"late_spread",-.12,"#aa5028","s","Wide"),
    ]:
        rows = data[data.training_set_in_place_of_late == key].set_index("comparison").loc[ROWS]
        points(axes[i],rows.estimate_pp,rows.lower95_pp,rows.upper95_pp,offset,color,marker,label)
    for ax, title, xlabel, letter in zip(axes,
            ["Early vs late choices","Early vs late choices","Replacements vs late"],
            ["Loss advantage at 20 epochs\n(nats)", "Accuracy at 100 epochs\n(percentage-point gain)", "Accuracy at 100 epochs\n(percentage-point gain)"], "abc"):
        ax.axvline(0,color="#777777",lw=.8,zorder=0)
        ax.axhline(.5,color="#d3d3d3",lw=.6,zorder=0)
        ax.set(ylim=(-.5,2.5),title=title,xlabel=xlabel)
        ax.tick_params(axis="y",length=0)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.text(-.035,1.23,f"({letter})",transform=ax.transAxes,weight="bold")
    axes[0].set(yticks=[2,1,0],yticklabels=["Beginners","Prior training","Difference\nbetween stages"],xlim=(-.165,.26),xticks=[-.1,0,.1,.2])
    for ax in axes[1:]:
        ax.set(xlim=(-5.5,10.5),xticks=[-5,0,5,10])
    axes[2].legend(frameon=False,loc="lower center",bbox_to_anchor=(.57,1.15),ncol=2,fontsize=7,
                   handlelength=.9,columnspacing=.8)
    for ext in ["png","svg","pdf"]:
        fig.savefig(HERE.parent/"figures"/f"figure_5.{ext}",dpi=380,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    (HERE.parent / "figures").mkdir(exist_ok=True)
    calculated = contrasts(pd.read_excel(BOOK,sheet_name="Paired test outcomes"))
    saved = pd.read_excel(BOOK,sheet_name="Figure 5 plotted values")
    assert calculated.iloc[:,:2].equals(saved.iloc[:,:2])
    np.testing.assert_allclose(calculated.iloc[:,2:],saved.iloc[:,2:],atol=1e-10)
    planned = pd.read_excel(BOOK, sheet_name="Planned loss contrast")
    losses = pd.read_excel(BOOK, sheet_name="20 epoch paired loss")
    primary = contrasts(losses, conditions=["early"], measure="loss")
    np.testing.assert_allclose(primary.iloc[:,2:], planned.iloc[:,1:], atol=1e-10)
    plot(calculated, planned)
