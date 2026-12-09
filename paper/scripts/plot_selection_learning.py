from pathlib import Path
from plot_paths import DATA as D, FIGURES as O, export_figure

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COND=['early','late','late_spread','late_cluster','random_fixed','random_resampled']
LABEL=['Epoch-10 selections','Epoch-100 selections','Widely spaced replacements','Closely spaced replacements','Fixed random views','Resampled random views']
COL=['#0072B2','#D55E00','#882255','#CC79A7','#777777','#222222']
STYLES=['-','--','-.',':','--','-'];MARKERS=['o','s','^','D','P','X']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def clean(ax,letter,title):
 ax.set_title(title,loc='left',pad=11)
 ax.text(-.12,1.08,letter,transform=ax.transAxes,fontweight='bold',fontsize=13)
 ax.grid(axis='x',color='#e6e6e6',lw=.5);ax.set_axisbelow(True)
def save(fig,out,name):
 export_figure(fig,out,name)
 plt.close(fig)
ss=pd.read_csv(D/'e18_source_learning_curves.csv')
source=pd.read_csv(D/'e18_source_recognizer_scores.csv')
fig,axs=plt.subplots(3,2,figsize=(8.4,8.7));fig.subplots_adjust(left=.10,right=.98,bottom=.11,top=.95,wspace=.35,hspace=.55)
for col,stage in enumerate([0,30]):
 for row,metric in enumerate(['accuracy_pct','loss']):
  ax=axs[row,col]
  for ci,(c,color,lab) in enumerate(zip(COND,COL,LABEL)):
   z=ss[(ss.stage==stage)&(ss.condition==c)].groupby('epoch')[metric].mean()
   ax.plot(z.index,z.values,color=color,lw=1.5,ls=STYLES[ci],marker=MARKERS[ci],ms=2.2,label=lab)
  ax.set_xlabel('Additional training epoch');ax.set_xlim(0,100);ax.set_xticks([0,20,40,60,80,100]);ax.set_ylabel('Accuracy (%)' if row==0 else 'Cross-entropy')
  ax.set_ylim((0,75) if row==0 else (1.1,4.1))
  clean(ax,'abcd'[row*2+col],('New classifier' if stage==0 else 'After 30 epochs on random views'))
for ax,ep,letter in zip(axs[2],[10,100],['e','f']):
 z=source[source.source_epoch==ep].groupby(['source_seed','condition']).accuracy_pct.mean().unstack()
 for s in range(5):ax.plot(range(4),z.loc[s,COND[:4]],color='#c7c7c7',lw=.7)
 for x,c in enumerate(COND[:4]):ax.scatter([x]*5,z[c],color=COL[x],s=13,zorder=3)
 ax.set_xticks(range(4),['Epoch 10','Epoch 100','Widely\nspaced','Closely\nspaced']);ax.set_ylabel('Selecting-model accuracy (%)');ax.set_ylim(45,92)
 clean(ax,letter,f'Selecting model at epoch {ep}')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,.008))
save(fig,O,'extended_data_3')
