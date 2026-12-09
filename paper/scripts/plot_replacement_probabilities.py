from plot_paths import DATA as D, FIGURES as O, export_figure
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
 'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
blue='#0072B2';orange='#C45000';gray='#666666';markers=['o','s','^','D','v']
def save(fig,name):
    export_figure(fig,O,name)
    plt.close(fig)

# ED10: three newly evaluated outcome scales; original raw-score plots remain ED1.
s=pd.read_csv(D/'replacement_probability_summary.csv');m=pd.read_csv(D/'replacement_probability_by_model.csv')
families=['expanded','expanded_like','foreshortened','foreshortened_like','remainder']
labels=['Expanded','Expanded-like','Foreshortened','Foreshortened-like','Remainder']
fig,axs=plt.subplots(3,1,figsize=(8.3,8.8))
fig.subplots_adjust(left=.25,right=.97,top=.97,bottom=.11,hspace=.60)
for ax,(k,scale,title,xlabel) in zip(axs,[('probability_difference',100,'a   Correct-category probability','Selected minus substituted set (percentage points)'),('correctness_difference',100,'b   Classification accuracy','Selected minus substituted set (percentage points)'),('loss_increase',1,'c   Category cross-entropy','Substituted minus selected set (nats)')]):
    for i,f in enumerate(families):
        r=s[(s.family==f)&(s.metric==k)].iloc[0]
        vals=m[(m.family==f)&(m.metric==k)].sort_values('model_index').value.to_numpy()*scale
        for j,v in enumerate(vals):ax.plot(v,i+(j-2)*.055,marker=markers[j],ms=4,color=gray,ls='')
        mean=r['mean']*scale;lo=r.ci95_low*scale;hi=r.ci95_high*scale
        ax.errorbar(mean,i+.21,xerr=[[mean-lo],[hi-mean]],fmt='D',ms=5,color=blue,capsize=3,lw=1.3)
    ax.axvline(0,ls=':',color=gray,lw=1)
    ax.set_yticks(range(5),labels);ax.invert_yaxis();ax.set_xlabel(xlabel);ax.set_title(title,loc='left')
fig.text(.25,.025,'Gray symbols: five individual models\nBlue diamonds and bars: mean and exploratory 95% interval',fontsize=9)
save(fig,'extended_data_2')
