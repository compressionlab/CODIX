import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':150})
def save(fig,path,quick):
 if quick:fig.text(.99,.995,'OFFLINE TEST ONLY',ha='right',va='top',fontsize=5,color='#a22')
 fig.savefig(path);plt.close(fig)

def pattern_figures(samples,curves,metrics,root,article,quick):
 rows,regions=samples['synthetic'];names=['CM','DM1','DM2','DM3','DIS','CMDIS'];x=np.array([(r['start']+r['end'])/2000 for r in rows]);end=rows[-1]['end']/1000
 fig,axes=plt.subplots(3,1,figsize=(3.45,4.0),sharex=True,gridspec_kw={'height_ratios':[.55,1.15,1.25]})
 ax=axes[0]
 for r in regions:
  start,stop=r['start']/1000,r['end']/1000;col={'structured':'#3465a4','matched':'#bbbbbb','background':'#eeeeee'}[r['kind']];ax.axvspan(start,stop,color=col,lw=0)
  if r['anomaly_start']>=0:ax.axvspan(r['anomaly_start']/1000,r['anomaly_end']/1000,color='#c43c39',lw=0)
  if r['kind']=='structured':ax.text((start+stop)/2,.5,r['motif'],ha='center',va='center',fontsize=6,rotation=90,color='white')
 ax.set_yticks([]);ax.set_ylabel('Design');ax.set_xlim(0,end)
 heat=np.array([[r[n] for r in rows] for n in names]);im=axes[1].imshow(heat,aspect='auto',interpolation='nearest',extent=[0,end,len(names)-.5,-.5],cmap='viridis');axes[1].set_yticks(range(len(names)),names);axes[1].set_ylabel('Information');cax=fig.add_axes([.88,.42,.025,.28]);cb=fig.colorbar(im,cax=cax);cb.set_label('bits/base',fontsize=7)
 axes[2].plot(x,[r['delta_DIS'] for r in rows],label='CM − DIS',lw=.7);axes[2].plot(x,[r['delta_CMDIS'] for r in rows],label='CM − CMDIS',lw=.7)
 for r in regions:
  if r['kind']=='structured':axes[2].axvspan(r['start']/1000,r['end']/1000,color='#3465a4',alpha=.07,lw=0)
  if r['anomaly_start']>=0:axes[2].axvspan(r['anomaly_start']/1000,r['anomaly_end']/1000,color='#c43c39',alpha=.2,lw=0)
 axes[2].axhline(0,color='.5',lw=.6);axes[2].legend(loc='best',fontsize=6);axes[2].set(xlabel='Position (kb)',ylabel='Gain (bits/base)');fig.subplots_adjust(left=.19,right=.84,bottom=.11,top=.95,hspace=.22);save(fig,article/'Profiles.pdf',quick)
