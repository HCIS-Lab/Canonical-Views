"""Plot all audited strict-pool runs; no training or model inference.

python3 plot_figure_4.py --data E27_E29_trajectories.csv --output figures
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_paths import DATA as D, FIGURES as O, export_figure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=D/'E27_E29_trajectories.csv')
    p.add_argument('--output',type=Path,default=O)
    a=p.parse_args()
    d=pd.read_csv(a.data)
    conditions=['free','expanded_family','no_expanded','remainder','remainder_matched']
    labels=['(1) All 114 views','(2) Expanded family only','(3) All except the expanded family','(4) All oblique views','(5) Oblique views matched in number to (2)']
    colors=['#222222','#0072B2','#009E73','#D55E00','#882255']
    styles=['-','--',(0,(5,2,1,2)),'-.',':']
    markers=['o','s','D','^','v']
    assert set(d.condition)==set(conditions)
    assert not d.duplicated(['condition','seed','epoch']).any()
    for _,g in d.groupby(['condition','seed']):assert list(g.sort_values('epoch').epoch)==list(range(1,101))
    assert all(d[d.condition==c].seed.nunique()==3 for c in conditions)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(8.7,3.75))
    fig.subplots_adjust(left=.07,right=.99,bottom=.17,top=.65,wspace=.29)
    plotted=[]
    for ax,k,panel,title in zip(axs,['policy_accuracy_pct','random_accuracy_pct','all_views_accuracy_pct'],'abc',
                               ['Initial image + five choices','Five random test views','All 114 test views']):
        for c,label,color,ls,marker in zip(conditions,labels,colors,styles,markers):
            z=d[d.condition==c].groupby('epoch')[k].agg(['mean','std'])
            x=z.index.to_numpy(); y=z['mean'].to_numpy(); sd=z['std'].to_numpy()
            ax.plot(x,y,label=label,color=color,ls=ls,lw=1.25,marker=marker,markevery=list(range(9,100,10)),ms=3,
                    markerfacecolor='white',markeredgewidth=.65)
            ax.fill_between(x,y-sd,y+sd,color=color,alpha=.09,lw=0)
            plotted.extend(dict(condition=c,metric=k,epoch=int(e),mean=float(m),sample_sd=float(s),n_runs=3) for e,m,s in zip(x,y,sd))
        ax.set_title(title,loc='left',pad=9)
        ax.text(-.15,1.075,panel,transform=ax.transAxes,fontweight='bold',fontsize=12)
        ax.grid(axis='y',color='#dddddd',lw=.5);ax.set_axisbelow(True)
        ax.set_xlabel('Training epoch');ax.set_ylabel('Accuracy (%)')
        ax.set_xlim(1,100);ax.set_ylim(20,95);ax.set_yticks([20,40,60,80]);ax.set_xticks([1,25,50,75,100])
    handles,names=axs[0].get_legend_handles_labels()
    # Legend above the three panels; no data-obscuring inset.
    fig.text(.52,.979,'Views the model can choose from during training',ha='center',va='top',weight='bold',color='#192e40')
    fig.legend(handles,names,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.52,.939),handlelength=3.1,columnspacing=2)
    export_figure(fig,a.output,'figure_4',width_mm=175);plt.close(fig)
    pd.DataFrame(plotted).to_csv(a.output/'figure_4_plotted_values.csv',index=False)
    (a.output/'figure_4_build.json').write_text(json.dumps({'source':str(a.data),'conditions':conditions,'n_runs_each':3,
        'epochs':100,'center':'mean','bands':'sample standard deviation','smoothing':False,'width_mm':175,
        'color_and_shape_redundancy':True,'new_training_or_inference':False},indent=2)+'\n')
    print('Exported Figure 4 with all five conditions, 15 runs and 100 epochs.')

if __name__=='__main__':main()
