"""Render Extended Data Figure 4 from the two held-out comparisons in Note 7."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from openpyxl import Workbook
from openpyxl.styles import Font

base = Path(__file__).resolve().parents[1]
figdir = base / 'figures'
figdir.mkdir(parents=True, exist_ok=True)
rows = []
def read_record(number, label, key, early, late, metric, panel):
    fname = f'record_{number}_estimates.csv'
    with (base / 'source_data' / fname).open() as src:
        data = {(r['comparison'], r[key]): r for r in csv.DictReader(src)}
    for epoch, stage in [(10, early), (100, late)]:
        r = data[stage, metric]
        rows.append((panel, label, epoch, *[100*float(r[k]) for k in ('estimate','lower95','upper95')],
                     fname, stage, metric))
read_record(38, 'Next camera changes', 'metric', 'first_early','first_late','next_camera_differs','a')
read_record(38, 'First added image', 'metric','first_early','first_late','immediate_E_minus_O_probability','b')
read_record(38, 'Four later images', 'metric','first_early','first_late','guidance_probability','b')
read_record(37, 'Final image', 'outcome','p10_r10','p100_r100','probability_gain','b')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.linewidth':.7})
fig, axs = plt.subplots(2,1,figsize=(6.4,4.7),gridspec_kw={'height_ratios':[1,2.0]})
fig.subplots_adjust(left=.245,right=.97,bottom=.125,top=.87,hspace=.85)
colors = {10:'#12688b',100:'#a34b20'}
markers = {10:'o',100:'s'}
for panel, ax in zip(('a','b'),axs):
    selected = [r for r in rows if r[0] == panel]
    labels = list(dict.fromkeys(r[1] for r in selected))
    for _, label, epoch, value, lo, hi, *_ in selected:
        y = labels.index(label) + (-.12 if epoch == 10 else .12)
        ax.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt=markers[epoch],color=colors[epoch],ms=5.1,elinewidth=1.3,capsize=2.8)
    ax.set_ylim(len(labels)-.54,-.54)
    ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.spines[['left','right','top']].set_visible(False)
    ax.grid(axis='x',color='#e4e5e6',linewidth=.6);ax.set_axisbelow(True)
    ax.text(-.30,1.13,panel,transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom')
axs[0].set_title('Where does the learner look next?',loc='left',fontweight='bold',fontsize=10,pad=9)
axs[0].set(xlim=(0,100),xticks=range(0,101,20),xlabel='Trials with a different next camera (%)')
axs[1].set_title('What do the images contribute to recognition?',loc='left',fontweight='bold',fontsize=10,pad=10)
axs[1].set(xlim=(-2,8),xticks=range(-2,9,2),xlabel='Expanded-family advantage in correct-category probability (points)')
axs[1].axvline(0,color='#54575a',lw=.9,zorder=0)
fig.legend([Line2D([],[],marker=markers[k],ls='none',color=colors[k]) for k in (10,100)],
           ['Epoch 10','Epoch 100'],ncol=2,loc='upper right',bbox_to_anchor=(.98,.995),frameon=False,columnspacing=1)
for ext in ('png','pdf'): fig.savefig(figdir/f'extended_data_view_choices.{ext}',dpi=400,facecolor='white')
wb=Workbook(); ws=wb.active; ws.title='Plotted contrasts'
ws.append(['Panel','Measure','Epoch','Mean','Lower 95%','Upper 95%','Source file','Comparison','Source measure'])
for row in rows:ws.append(row)
ws.freeze_panes='D2'
for col,w in zip('ABCDEFGHI',[10,24,12,15,15,15,32,20,40]):ws.column_dimensions[col].width=w
for c in ws[1]:c.font=Font(bold=True)
for row in ws.iter_rows(min_row=2,min_col=4,max_col=6):
    for cell in row:cell.number_format='0.00'
ws=wb.create_sheet('Units');ws.append(['Panel a','Percent of paired trials across all starts, averaged over runs and objects.'])
ws.append(['Panel b','Probability contrasts in percentage points. Positive values favor the expanded-family branch or candidates.'])
ws.append(['Intervals','Paired crossed bootstrap, 20,000 draws over runs and objects within fixed categories.'])
ws.column_dimensions['A'].width=15;ws.column_dimensions['B'].width=115
wb.save(figdir/'Source_Data_Earlier_and_Final_Choices.xlsx')
