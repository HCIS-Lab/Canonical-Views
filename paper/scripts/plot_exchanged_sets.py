from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_paths import DATA as D, FIGURES as O, export_figure
data=list(csv.DictReader((D/'E30_run_cell_means.csv').open()))
expected={(seed,recognizer,source) for seed in range(3) for recognizer in ('free','no_expanded') for source in ('free','no_expanded')}
keys=[(int(row['seed']),row['recognizer'],row['selection_source']) for row in data]
if len(keys)!=12 or set(keys)!=expected:raise ValueError('Expected exactly three complete pairs, four cells each.')
style={'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
       'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False}
with plt.rc_context(style):
    fig,axes=plt.subplots(1,2,figsize=(175/25.4,96/25.4))
    fig.subplots_adjust(left=.09,right=.98,bottom=.32,top=.80,wspace=.30)
    for j,(ax,measure,label) in enumerate(zip(axes,['accuracy_pct','category_loss'],['Accuracy (%)','Category loss (natural-log units)'])):
        for model,color,marker,ls in [('free','#0072B2','o','-'),('no_expanded','#D55E00','s','--')]:
            v=np.array([[float(next(r[measure] for r in data if int(r['seed'])==seed and r['recognizer']==model and r['selection_source']==source)) for source in ['free','no_expanded']] for seed in range(3)])
            for row in v:ax.plot([0,1],row,color=color,ls=ls,lw=.7,alpha=.60,marker=marker,mfc='white',ms=3,mew=.7)
            ax.plot([0,1],v.mean(0),color=color,ls=ls,lw=1.7,marker=marker,ms=5,mew=.7)
        ax.set(xticks=[0,1],xticklabels=['All views\navailable','Expanded family\nexcluded'],ylabel=label,xlim=(-.18,1.18))
        ax.tick_params(labelsize=8);ax.grid(axis='y',alpha=.15,lw=.5)
        ax.text(-.20,1.10,chr(97+j),transform=ax.transAxes,fontweight='bold',fontsize=10)
    axes[0].set(ylim=(78,87),yticks=[78,80,82,84,86])
    axes[1].set(ylim=(.60,1.05),yticks=[.6,.7,.8,.9,1.0])
    fig.text(.52,.105,'Learner that originally selected the image sets',ha='center',fontsize=8)
    handles=[Line2D([0],[0],color='#0072B2',marker='o',lw=1.3,label='Recognizer trained with all views'),
             Line2D([0],[0],color='#D55E00',marker='s',ls='--',lw=1.3,label='Recognizer trained without expanded family')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),frameon=False,ncol=1,fontsize=8)
    fig.text(.52,.035,'Thin lines: three runs     Thick lines: run means     No further training',ha='center',fontsize=7.5)
    for ext in ['png','pdf','svg']:fig.savefig(O/f'supplementary_2.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
