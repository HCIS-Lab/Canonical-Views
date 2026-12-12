"""Supplementary Data 1, record 45. Added-view comparisons from Note 7."""
from plot_paths import DATA as D, DIAGNOSTICS as O
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.0,'axes.linewidth':.6,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
d=pd.read_csv(D/'e22_run_contrasts.csv');d=d[d.metric=='probability_gain'];v=d.pivot(index='seed',columns='epoch',values='expanded_minus_other').sort_index();v=100*v;epochs=v.columns.values
# The archived crossed interval is reported in percentage points.
outcomes = pd.read_csv(D / "added_view_outcomes.csv").set_index("Measure")
estimate = outcomes.loc["Correct-category probability gain"].iloc[0]
mean_text, interval = estimate.split(" [")
lo, hi = (float(x) for x in interval.rstrip("]").split(", "))
mean = (v[100] - v[10]).mean()
assert np.isclose(mean, float(mean_text), atol=0.00001)
fig,axs=plt.subplots(1,2,figsize=(175/25.4,88/25.4),layout='constrained',gridspec_kw={'width_ratios':[1.45,1]})
for row in v.values:axs[0].plot(epochs,row,color='#A5A5A5',marker='o',markersize=3,lw=.7)
axs[0].plot(epochs,v.mean().values,color='#0072B2',marker='D',markersize=4,lw=1.8,label='Mean of five runs');axs[0].legend(frameon=False,fontsize=7,loc='lower left')
axs[0].set(xlabel='Training checkpoint (epoch)',ylabel='Expanded-family minus other-view\ncorrect-category probability gain (pp)',xticks=epochs,title='Relative benefit of an added image');axs[0].axhline(0,ls='--',color='#666666',lw=.8)
vals=v[100].values-v[10].values;axs[1].scatter(np.linspace(-.065,.065,5),vals,color='#777777',s=22,zorder=3);axs[1].errorbar(.22,mean,yerr=[[mean-lo],[hi-mean]],color='#0072B2',fmt='D',markersize=5,capsize=3,lw=1.4)
axs[1].set(xticks=[0,.22],xticklabels=['Five runs','Mean and\n95% interval'],ylabel='Change in probability gain (pp)',title='Epoch 100 minus epoch 10',xlim=(-.15,.4));axs[1].axhline(0,ls='--',color='#666666',lw=.8)
for i,ax in enumerate(axs):ax.text(-.18,1.10,chr(97+i),fontweight='bold',transform=ax.transAxes);ax.grid(axis='y',color='#E8E8E8',lw=.6);ax.set_axisbelow(True)
for ext in ['png','pdf','svg']:
    fig.savefig(O/f'record_45_added_views.{ext}',dpi=450,facecolor='white')
plt.close(fig)
