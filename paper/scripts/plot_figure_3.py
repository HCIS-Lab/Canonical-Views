"""Plot the 100-epoch Figure 3 trajectories from the distributed Excel workbook."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def main():
    here=Path(__file__).resolve().parent
    book=here.parent/'source_data/Source_Data_Figure_3.xlsx'
    observed=pd.read_excel(book,sheet_name=0)
    compared=pd.read_excel(book,sheet_name='View-family counts matched')
    shared=pd.read_excel(book,sheet_name='Shared camera frequencies')
    joint=pd.read_excel(book,sheet_name='Three cues in the same image')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'axes.linewidth':0.75,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,4,figsize=(7.2,2.45))
    fig.subplots_adjust(left=.06,right=.986,bottom=.18,top=.69,wspace=.54)
    panels=[('ellipse_aspect_ratio','Silhouette elongation','Aspect ratio'),('bilateral_symmetry','Bilateral symmetry','Symmetry'),('edge_entropy','Edge directions','Normalized entropy')]
    for letter,ax,(metric,title,unit) in zip('abc',axes,panels):
        group=observed.groupby('epoch')['selected_'+metric]
        sel=group.mean();sd=group.std();pool=observed.groupby('epoch')['candidate_'+metric].mean()
        matched=compared[compared.metric==metric].groupby('epoch').mix.mean()
        assert len(sel)==len(matched)==100
        ax.fill_between(sel.index,sel-sd,sel+sd,color='#0072B2',alpha=.13,lw=0)
        l1,=ax.plot(sel.index,sel,color='#0072B2',lw=1.65,label='Selected images',zorder=3)
        l2,=ax.plot(matched.index,matched,color='#A24707',ls='-.',lw=1.2,label='Random within each family')
        l3,=ax.plot(pool.index,pool,color='#363636',ls='--',lw=1.05,label='All available images')
        pooled=shared[shared.metric==metric].groupby('epoch').same_camera_weights_for_all_objects.mean()
        l4,=ax.plot(pooled.index,pooled,color='#79529A',ls=(0,(1.4,1.3)),lw=1.35,label='Same camera use for every object',zorder=2.8)
        ax.set_xlim(1,100);ax.set_xticks([1,50,100]);ax.set_ylabel(unit);ax.set_xlabel('Epoch')
        ax.set_title(title,loc='left',fontsize=7.6,pad=6)
        ax.text(-.23,1.06,letter,transform=ax.transAxes,fontsize=10,fontweight='bold')
        ax.tick_params(length=2.5,pad=2);ax.grid(axis='y',color='.89',lw=.5);ax.set_axisbelow(True)
    ax=axes[3]
    dist=100*joint.groupby('epoch')[['selected','three_family_matched','available','shared_camera']].mean()
    sd=100*joint.groupby('epoch').selected.std()
    ax.fill_between(dist.index,dist.selected-sd,dist.selected+sd,color='#0072B2',alpha=.13,lw=0)
    for col,handle in zip(['selected','three_family_matched','available','shared_camera'],[l1,l2,l3,l4]):
        ax.plot(dist.index,dist[col],color=handle.get_color(),lw=handle.get_linewidth(),ls=(0,(1.4,1.3)) if col=='shared_camera' else handle.get_linestyle(),zorder=3 if col=='selected' else 2)
    ax.set(xlim=(1,100),ylim=(0,45),xticks=[1,50,100],yticks=[0,10,20,30,40],xlabel='Epoch',ylabel='Views (%)')
    ax.set_title('All three in one view',loc='left',fontsize=7.6,pad=6)
    ax.text(-.23,1.06,'d',transform=ax.transAxes,fontsize=10,fontweight='bold')
    ax.tick_params(length=2.5,pad=2);ax.grid(axis='y',color='.89',lw=.5);ax.set_axisbelow(True)
    fig.legend(handles=[l1,l2,l3,l4],loc='upper center',bbox_to_anchor=(.505,1.005),ncol=2,frameon=False,fontsize=7.6,handlelength=2.4,columnspacing=1.8,labelspacing=.28)
    out=here.parent/'figures';out.mkdir(parents=True,exist_ok=True);fig.savefig(out/'figure_3.png',dpi=410);fig.savefig(out/'figure_3.pdf');plt.close(fig)
if __name__=='__main__':main()
