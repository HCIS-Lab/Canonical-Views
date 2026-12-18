"""Supplementary Fig. 6 (Note 8). Accuracy on MOCHI."""
from plot_paths import DATA as D, FIGURES as O, export_figure
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
 'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def finish(fig,name):
 export_figure(fig,O,name,width_mm=175);plt.close(fig)
def panel(ax,label,title):
 ax.set_title(title,loc='left',pad=9);ax.text(-.12,1.07,label,transform=ax.transAxes,fontweight='bold',fontsize=12)
 ax.grid(axis='y',color='#dddddd',lw=.5);ax.set_axisbelow(True)
conditions=['free','expanded_family','remainder','remainder_matched']
colors=['#222222','#0072B2','#D55E00','#882255']
df=pd.read_csv(D/'E28_by_run.csv'); baseline=df[df.model=='imagenet'].iloc[0]
fig,axs=plt.subplots(1,2,figsize=(8.3,3.7));fig.subplots_adjust(left=.09,right=.99,bottom=.29,top=.78,wspace=.31)
names=['All views\navailable','Expanded\nfamily only','Oblique\nonly','Count-matched\noblique']
for ax,metric,lab,title,ylab in zip(axs,['raw_accuracy_pct','macro_chance_adjusted_score'],'ab',['Trial-average accuracy','Equal-weight condition groups'],['Accuracy (%)','Chance-adjusted score']):
 for i,cond in enumerate(conditions):
  vals=df[df.condition==cond][metric].to_numpy()
  ax.scatter(i+np.linspace(-.08,.08,3),vals,s=25,color=colors[i],marker=['o','s','^','D'][i],zorder=4)
  ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='_',color='#222222',capsize=3,ms=15,lw=1)
 ax.axhline(baseline[metric],color='#777777',ls='--',label='ImageNet initialization')
 chance=float(baseline.raw_chance_pct) if lab=='a' else 0
 ax.axhline(chance,color='#222222',ls=':',label='Chance')
 ax.set_xticks(range(4),names);ax.set_ylabel(ylab);panel(ax,lab,title)
 ax.set_ylim((29,43) if lab=='a' else (-2,17))
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
finish(fig,'supplementary_6')
