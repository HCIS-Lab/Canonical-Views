import string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_paths import DATA as D, FIGURES as O, export_figure
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
C=['#0072B2','#E69F00','#882255','#CC79A7','#666666','#56B4E9','#D55E00','#332288']
TC=['#0077BB','#AA3377','#EE7733','#9B870C','#555555']
TSTYLE=['-','--',':','-.',(0,(5,2,1,2))];TMARK=['o','^','s','D','x']
MARK=['o','s','^','D','v','P','X','h']
F=['Expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder'];M=['expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder']
CL={'free':'Unrestricted','expanded_family':'Expanded family','foreshortened_family':'Foreshortened family','foreshortened_family_remainder':'Foreshortened family + remainder','remainder':'Remainder','freeze_10':'Freeze 10','freeze_20':'Freeze 20','freeze_30':'Freeze 30','freeze_40':'Freeze 40','freeze_50':'Freeze 50'}
RP=['frozen_10','frozen_20','frozen_30','final_from_start','evolving','shuffled','family_matched_random','random_views']
RL=['Epoch 10 throughout','Epoch 20 throughout','Epoch 30 throughout','Epoch 100 throughout','Recorded evolving','Temporally shuffled','Family-matched replacement','Random views']
def tag(axis,letter):
    axis.text(-.13,1.09,letter,transform=axis.transAxes,fontsize=12,fontweight="bold",va="bottom")

def save(fig,name):
    fig.text(.5,1.065,"Original selection-learning rule (Methods)",ha="center",fontsize=9,color="#444")
    export_figure(fig,O,name)
    plt.close(fig)

current='extended_data_1';rep=pd.read_csv(D/'replacement_runs.csv');fig,axes=plt.subplots(2,2,figsize=(9,5.8),gridspec_kw={'height_ratios':[1,1.2]})
for j,(metric,title) in enumerate([('delta_replace_correct_logit','Correct-category score'),('delta_replace_prediction_margin','Gap between highest scores')]):
 ax=axes[0,j];tag(ax,string.ascii_lowercase[j]);z=rep.groupby(['view_family','epoch'])[metric].mean().unstack().reindex(F);im=ax.imshow(z,vmin=-.6,vmax=.6,cmap='RdBu_r',aspect='auto');ax.set_yticks(range(5),F);ax.set_xticks(range(10),range(10,101,10));ax.set_xlabel('Source-selection epoch');ax.set_title(title)
 for y in range(5):
  for x in range(10):ax.text(x,y,f'{z.iloc[y,x]:.2f}',ha='center',va='center',fontsize=6.7,color='white' if abs(z.iloc[y,x])>.38 else 'black')
 ax=axes[1,j];tag(ax,string.ascii_lowercase[j+2]);ax.axvline(0,color='#888',lw=.8);ax.set_yticks(range(5),F);ax.set_xlabel('Original minus replacement at source epoch 100')
 for i,fam in enumerate(F):
  v=rep[(rep.epoch==100)&(rep.view_family==fam)][metric];ax.scatter(v,np.full(len(v),i)+np.linspace(-.08,.08,len(v)),s=18,color=TC[i],marker=TMARK[i]);ax.errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='D',mfc='white',mec='black',ecolor='black',ms=4,capsize=3)
 ax.invert_yaxis()
fig.tight_layout(h_pad=2,w_pad=3);save(fig,current)
current='supplementary_1';co=pd.read_csv(D/'replacement_correlations.csv');co=co[(co.scope=='epoch')&(co.cue_basis=='selected_minus_replacement')&(co.method=='spearman')];fig,axes=plt.subplots(2,1,figsize=(8,4.2))
for j,obj in enumerate(['correct_logit','prediction_margin']):
 ax=axes[j];tag(ax,string.ascii_lowercase[j]);z=co[co.objective==obj].pivot(index='feature',columns='epoch',values='correlation').reindex(['ellipse_aspect_ratio','bilateral_symmetry','edge_entropy']);ax.imshow(z,vmin=-.2,vmax=.2,cmap='RdBu_r',aspect='auto');ax.set_yticks(range(3),['Ellipse aspect ratio','Bilateral symmetry','Edge-orientation entropy']);ax.set_xticks(range(10),range(10,101,10));ax.set_title(['Correct-category score','Gap between highest scores'][j]);ax.set_xlabel('Source-selection epoch')
 for y in range(3):
  for x in range(10):ax.text(x,y,f'{z.iloc[y,x]:.3f}',ha='center',va='center',fontsize=8,color='white' if abs(z.iloc[y,x])>.14 else 'black')
fig.tight_layout(h_pad=1.5);save(fig,current)
