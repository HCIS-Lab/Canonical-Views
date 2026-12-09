from pathlib import Path
import argparse,json,string
from PIL import Image
from plot_paths import DATA as D, FIGURES as O, export_figure

from matplotlib.path import Path as MplPath
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,FancyBboxPatch,FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
C=['#0072B2','#E69F00','#882255','#CC79A7','#666666','#56B4E9','#D55E00','#332288']
TC=['#0077BB','#AA3377','#EE7733','#9B870C','#555555']
TSTYLE=['-','--',':','-.',(0,(5,2,1,2))];TMARK=['o','^','s','D','x']
MARK=['o','s','^','D','v','P','X','h']
F=['Expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder'];M=['expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder']
CL={'free':'Unrestricted','expanded_family':'Expanded family','foreshortened_family':'Foreshortened family','foreshortened_family_remainder':'Foreshortened family + remainder','remainder':'Remainder','freeze_10':'Freeze 10','freeze_20':'Freeze 20','freeze_30':'Freeze 30','freeze_40':'Freeze 40','freeze_50':'Freeze 50'}
RP=['frozen_10','frozen_20','frozen_30','final_from_start','evolving','shuffled','family_matched_random','random_views']
RL=['Epoch 10 throughout','Epoch 20 throughout','Epoch 30 throughout','Epoch 100 throughout','Recorded evolving','Temporally shuffled','Family-matched replacement','Random views']
ten=pd.read_csv(D/'TEN_RUN_TRAJECTORIES.csv')
ten['condition']='free'
corrected=ten
AS=D/'object_examples'
manifest=[]; plotted=[]
def save(fig,name):
 fig.text(.5,.965,'ResNet-18: ten runs | TinyViT: five runs',ha='center',fontsize=9,color='#444')
 export_figure(fig,O,name);plt.close(fig)
def tag(ax,s):ax.text(-.13,1.09,s,transform=ax.transAxes,fontsize=12,fontweight='bold',va='bottom')
def curve(ax,g,x,y,label,color,scale=1,ls='-',band=True):
 z=g.groupby(x)[y].agg(['mean','std','count']);xx=z.index.to_numpy();v=z['mean'].to_numpy()*scale;sd=z['std'].fillna(0).to_numpy()*scale
 # Redundant style/shape cues keep series identifiable without hue alone.
 style,marker=ls,'o'
 if label in F:
  idx=F.index(label);color=TC[idx];style=TSTYLE[idx];marker=TMARK[idx]
 elif current in ['figure_1','extended_data_3'] and label in ['Expanded family','Foreshortened family','Remainder']:
  idx=['Expanded family','Foreshortened family','Remainder'].index(label);color=[TC[0],TC[2],TC[4]][idx];style=['-','--','-.'][idx];marker=['o','s','^'][idx]
 elif label in CL.values():
  idx=list(CL.values()).index(label);style=['-','--','-.',':'][idx%4];marker=MARK[idx%len(MARK)]
 elif label in RL:
  idx=RL.index(label);style=['-','--','-.',':'][idx%4];marker=MARK[idx]
 elif label in ['Policy selected (6)','All candidates (114)','Random (5)']:
  marker=['o','s','^'][['Policy selected (6)','All candidates (114)','Random (5)'].index(label)]
 elif label.endswith('(1)'):
  idx=F.index(label[:-4]);color=TC[idx];style=['--',':','--',':','-.'][idx];marker=TMARK[idx]
 elif label in ['Straight-on','Nearby']:style='-' if label=='Straight-on' else '--';marker='o' if label=='Straight-on' else 's'
 ax.plot(xx,v,label=label,color=color,lw=1.6,ls=style,marker=marker,markersize=3,markevery=max(1,len(xx)//6),markerfacecolor='white',markeredgewidth=.8)
 if band:ax.fill_between(xx,v-sd,v+sd,color=color,alpha=.12,lw=0)
 for xi,vi,si,ni in zip(xx,v,sd,z['count']):plotted.append(dict(figure=current,panel=ax.get_label(),series=label,x=xi,mean=vi,sd=si,n=ni))
 ax.set_xlabel('Training epoch');ax.set_xlim(min(xx),max(xx));ax.grid(axis='y',alpha=.15)
# Corrected data for the primary preference figure only.
free=corrected[corrected.condition=='free'].copy();free['training_epoch']=free.epoch
for out,source in zip(M,['expanded_share_pct','expanded_like_share_pct','foreshortened_share_pct','foreshortened_like_share_pct','remainder_share_pct']):free[out]=free[source]/100
free['expanded_family']=free.expanded+free['Expanded-like'];free['foreshortened_family']=free.Foreshortened+free['Foreshortened-like']
# Fig 1: actual supplied object examples, multiview feedback and measured trajectories.
current='figure_1';fig=plt.figure(figsize=(8.3,8.7));gs=fig.add_gridspec(4,2,height_ratios=[1.12,1.15,1.3,1.3],hspace=.85,wspace=.45)
asset=json.loads((AS/'object_examples.json').read_text())
a=fig.add_subplot(gs[0,:]);a.axis('off');tag(a,'a');a.set_title('Example camera directions and view types for one car',loc='left',pad=12)
a.text(-.13,.97,'Camera for\nthis image',ha='left',va='top',fontweight='bold',fontsize=8,transform=a.transAxes)
a.text(-.13,-.03,'View type',ha='left',va='top',fontweight='bold',fontsize=8,transform=a.transAxes)
for i,v in enumerate(asset['views']):
 example=np.asarray(Image.open(AS/v['file']).convert('RGB')); x0,y0,x1,y1=asset['display_viewport']['pixel_bounds'];example=example[y0:y1,x0:x1];sub=a.inset_axes([i/5+.04,.12,.12,.65]);sub.imshow(example,interpolation='none');sub.axis('off')
 a.text(i/5+.10,.97,["Straight-on","Nearby","Straight-on","Nearby","Other"][i],ha='center',va='top',fontsize=8.1,transform=a.transAxes)
 a.text(i/5+.10,-.03,v['name'],ha='center',va='top',fontsize=8,transform=a.transAxes)
b=fig.add_subplot(gs[1,:]);b.axis('off');b.set_xlim(-.2,10.3);b.set_ylim(-.7,2.2);tag(b,'b')
# Multi-image experience is explicit; sequence-level mechanics belong in Methods.
for x,w,txt in [(0,2.25,'Learned view\nselection'),(7.0,3.0,'Combine views\nRecognize object category')]:
 b.add_patch(FancyBboxPatch((x,.7),w,1.0,boxstyle='round,pad=.035',fc='#eef3f6',ec='#555',lw=1));b.text(x+w/2,1.2,txt,ha='center',va='center',fontsize=9)
b.text(4.55,2.04,'Multiple views of one object',ha='center',fontsize=9)
for i,v in enumerate([asset['views'][j] for j in [0,2,4]]):
 example=np.asarray(Image.open(AS/v['file']).convert('RGB')); x0,y0,x1,y1=asset['display_viewport']['pixel_bounds'];example=example[y0:y1,x0:x1];thumb=b.inset_axes([3.0+i*1.1,.72,1.05,1.0],transform=b.transData);thumb.imshow(example,interpolation='none');thumb.axis('off')
for x0,x1 in [(2.3,2.9),(6.4,6.9)]:b.add_patch(FancyArrowPatch((x0,1.2),(x1,1.2),arrowstyle='-|>',mutation_scale=11,lw=1,color='#333'))
# The return path exits below the recognizer, clears both boxes, and points up.
path=MplPath([(8.5,.62),(8.5,-.03),(1.125,-.03),(1.125,.62)],[MplPath.MOVETO,MplPath.LINETO,MplPath.LINETO,MplPath.LINETO])
b.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=13,color=C[0],lw=1.6))
b.text(4.9,-.46,'Recognition feedback updates selection; selected images train recognition',ha='center',fontsize=8,color='#333333')
replication=pd.read_csv(D/'E20_E21_trajectories.csv')
for column,(data,title) in enumerate([(corrected[corrected.condition=='free'],'ResNet-18'),(replication[(replication.suite=='E21')&(replication.condition=='free')],'TinyViT')]):
 c=fig.add_subplot(gs[2,column],label='cd'[column]);tag(c,'cd'[column]);c.set_title(title+': straight-on and nearby',loc='left')
 for metric,label,color,prior in [('planar_share_pct','Straight-on',C[0],6/114),('near_planar_share_pct','Nearby',C[1],24/114)]:
  curve(c,data,'epoch',metric,label,color);c.axhline(prior*100,color=color,ls=':',lw=1)
 c.set_xticks([1,25,50,75,100]);c.set_ylabel('Selected views (%)');c.set_ylim(0,75);c.legend(loc='upper left',ncol=2,frameon=False,fontsize=7)
# Within the same 30 cameras, the end-facing views are the complement of the expanded family.
free['matched_end'] = (free.planar_share_pct + free.near_planar_share_pct) / 100 - free.expanded_family
assert free.matched_end.min() >= -1e-10
availability = pd.read_csv(D/'held_out_camera_counts.csv')
matched = availability[availability.camera_group.isin(['straight-on', 'nearby'])]
is_expanded = matched.view_type.isin(['expanded','expanded-like'])
n_length = matched.loc[is_expanded,'count'].sum()
n_end = matched.loc[~is_expanded,'count'].sum()
n_images = availability['count'].sum()
e=fig.add_subplot(gs[3,0],label='e');tag(e,'e');e.set_title('ResNet-18: same 30 camera angles',loc='left')
for key,label,color,count,style in [
    ('expanded_family','Length-exposing',C[0],n_length,'-'),
    ('matched_end','End-facing',TC[2],n_end,'--'),
]:
    curve(e,free,'training_epoch',key,label,color,100,ls=style)
    e.axhline(100*count/n_images,color=color,ls=':',lw=.8)
e.set_ylabel('Share of all choices (%)');e.set_ylim(0,75)
e.legend(fontsize=7,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.38),ncol=1)
f=fig.add_subplot(gs[3,1],label='f');tag(f,'f');f.set_title('ResNet-18: five view types',loc='left')
for m,l,col in zip(M,F,C):curve(f,free,'training_epoch',m,l,col,100,band=False)
f.set_ylim(0,90);f.set_ylabel('Selected views (%)');f.legend(fontsize=7,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.38),ncol=2,columnspacing=.8,handlelength=1.4,labelspacing=.35)
save(fig,current)
