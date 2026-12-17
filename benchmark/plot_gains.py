import matplotlib
matplotlib.use("Agg")
import pandas as pd,numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
a=pd.read_csv('Gains_matched.tsv',sep='\t',index_col=0); b=pd.read_csv('Gains_common_CM.tsv',sep='\t',index_col=0)
labels=[]
for s in a.index:
    if s.startswith('Caenorhabditis_'): labels.append(r'$\it{C.\ '+s.split('_')[1]+'}$')
    elif s.startswith('Pristionchus_'): labels.append(r'$\it{P.\ pacificus}$')
    else: labels.append({'HSV2':'HSV-2','KSHV':'HHV-8','HHV6A':'HHV-6A','HHV6B':'HHV-6B','HHV7':'HHV-7','Yeast_chrI':'Yeast chr. I','Yeast_chrIII':'Yeast chr. III','Yeast_chrXII':'Yeast chr. XII'}.get(s,s))
fig,axs=plt.subplots(1,2,figsize=(9.6,5.4),gridspec_kw={'width_ratios':[8,5]}); fig.subplots_adjust(left=.145,right=.985,top=.88,bottom=.13,wspace=.065)
for ax,df,title,cols in zip(axs,[a,b],['(a) Distance-model gains','(b) Overall neural gains'],[['1','1 CR','123','123 CR','1','1 CR','13','13 CR'],['CMNN','1','1 CR','13','13 CR']]):
    v=df.values; limit=.5 if ax is axs[0] else 4; norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit); im=ax.imshow(v,cmap='RdBu',norm=norm,aspect='auto'); ax.set_title(title,fontsize=11,pad=23); ax.set_xticks(range(len(cols)),cols,fontsize=8); ax.xaxis.tick_top(); ax.tick_params(length=0); ax.set_yticks(range(len(labels)),labels if ax is axs[0] else ['']*len(labels),fontsize=8)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]): ax.text(j,i,f'{v[i,j]:+.2f}',ha='center',va='center',fontsize=7,color='white' if abs(norm(np.clip(v[i,j],-limit,limit))-.5)>.32 else 'black')
    for i in [7.5,8.5,11.5]: ax.axhline(i,color='black',lw=.8)
    ax.set_xticks(np.arange(-.5,len(cols),1),minor=True); ax.set_yticks(np.arange(-.5,len(labels),1),minor=True); ax.grid(which='minor',color='white',linewidth=.45); ax.tick_params(which='minor',length=0)
    cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.035,fraction=.045,aspect=35,extend='both' if ax is axs[0] else 'neither',ticks=np.arange(-.4,.41,.2) if ax is axs[0] else np.arange(-4,5)); cb.set_label('Compression gain (%)',fontsize=8); cb.ax.tick_params(labelsize=7)
axs[0].axvline(3.5,color='black',lw=1.1); axs[0].text(.25,1.055,'Conventional',ha='center',transform=axs[0].transAxes,fontsize=8); axs[0].text(.75,1.055,'Neural',ha='center',transform=axs[0].transAxes,fontsize=8)
fig.savefig('Gains.pdf'); fig.savefig('Gains.png',dpi=220); plt.close(fig)
