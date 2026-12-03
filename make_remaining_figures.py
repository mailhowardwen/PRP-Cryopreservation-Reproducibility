"""Reconstruct remaining figures from published supplementary numerical tables.
The original approved figure files may have a different graphical layout.
Microscopy panels are available only as published article/supplement figures; no image input is used.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
P=Path(__file__).resolve().parent; O=P/'audit_figures'; O.mkdir(exist_ok=True); I=P/'local_inputs'; M=P/'PRP_nested_LODO'
plt.rcParams.update({'font.family':'Noto Serif CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':True,'figure.dpi':300})
months=[0,1,2,3,4,5,6,7,8,9,12]; gfs=['PDGF-AB','EGF','TGF-β1']; B=pd.read_csv(I/'baseline_full.csv'); L=pd.read_csv(M/'longitudinal.csv'); Z=pd.read_csv(I/'platelet_long.csv'); F=pd.read_csv(I/'flag_raw.csv')
def save(fig,n):
 fig.savefig(O/f'{n}.png',dpi=300,bbox_inches='tight');plt.close(fig)
if True:
 # All original-scale individual trajectories; marker and line type designate temperature.
 labels={'PLT':'Platelet count (×10³/μL)','MPV':'MPV (fL)','PDW':'PDW (fL)','P-LCR':'P-LCR (%)'}
 for j,(v,df) in enumerate([(v,Z[Z.Outcome==v]) for v in labels]+[(g,pd.concat([L[L.GF==g].rename(columns={'Concentration':'Value'}),pd.DataFrame({'Donor':B.Donor,'Temp':0,'Month':0,'Value':B[g]})])) for g in gfs]):
  fig,ax=plt.subplots(figsize=(7.8,5)); donors=sorted(df.Donor.unique()); colors=plt.get_cmap('tab20').colors
  for k,d in enumerate(donors):
   for t,ls,mk in [(-20,'-','o'),(-80,'--','s')]:
    a=df[(df.Donor==d)&df.Temp.isin([0,t])].sort_values('Month'); ax.plot(a.Month,a.Value,color=colors[k],ls=ls,marker=mk,ms=3,lw=.85,label=f'Donor {d}' if t==-20 else None)
  handles,leglabels=ax.get_legend_handles_labels();from matplotlib.lines import Line2D
  handles += [Line2D([0],[0],color='black',ls='-',marker='o',label='−20°C'),Line2D([0],[0],color='black',ls='--',marker='s',label='−80°C')];leglabels += ['−20°C','−80°C'];ax.legend(handles,leglabels,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=5,fontsize=7,frameon=True)
  ax.set(xlabel='Month',ylabel=labels.get(v,f'{v} (pg/mL)'),xticks=months)
  n=f'Figure_S1{chr(65+j)}_{v}' if j<4 else f'Figure_S5{chr(65+j-4)}_{v}';save(fig,n)
 # PCA sign conventions, recomputed from longitudinal data, not hard-coded loadings.
 x=np.log(L.Concentration).groupby([L.Donor,L.GF]).mean().unstack()[gfs].to_numpy(); x=(x-x.mean(0))/x.std(0); p=PCA(svd_solver='full').fit(x);c=p.components_.copy(); c[0]*=1 if c[0].sum()>=0 else -1;c[1]*=1 if c[1,2]>=0 else -1
 fig,ax=plt.subplots(figsize=(5.7,4)); vals=p.explained_variance_ratio_*100; bars=ax.bar(['PC1','PC2','PC3'],vals,color='#47779d');ax.bar_label(bars,fmt='%.2f%%',padding=3);ax.set(ylabel='Explained variance (%)',ylim=(0,105));save(fig,'Figure_4A')
 fig,ax=plt.subplots(figsize=(6.4,4.2));z=np.arange(3);ax.bar(z-.18,c[0],.36,label='PC1',color='#47779d');ax.bar(z+.18,c[1],.36,label='PC2',color='#de893b');ax.axhline(0,color='black',lw=.8);ax.set(xticks=z,xticklabels=gfs,ylabel='Eigenvector coefficient',ylim=(-.85,.85));ax.legend(frameon=True);save(fig,'Figure_4B')
 # Donor RMSE from regenerated held-out predictions.
 pred=pd.read_csv(M/'OOF_predictions.csv'); fig,ax=plt.subplots(figsize=(9,4.5)); donors=sorted(pred.Donor.unique()); z=np.arange(len(donors));
 for j,model in enumerate(['PLT-only','GF-only','Nested GFP']):
  a=pred.assign(sq=(pred[model]-pred.Observed_log)**2).groupby('Donor').sq.mean().reindex(donors).pow(.5);ax.bar(z+(j-1)*.25,a,.24,label=model)
 ax.set(xticks=z,xticklabels=donors,xlabel='Donor',ylabel='RMSE (natural-log concentration)');ax.legend(frameon=True);save(fig,'Figure_6')
 # Flag heatmap. Every cell is computed from local input.
 conditions=[('Whole blood',0),('Fresh PRP',0)]+[(str(t),m) for t in [-20,-80] for m in months[1:]]
 fig,ax=plt.subplots(figsize=(11,5));a=np.zeros((len(donors),len(conditions)),int)
 for i,d in enumerate(donors):
  for j,(t,m) in enumerate(conditions):
   r=F[(F.Donor==d)&(F.Condition.astype(str)==t)&(F.Month==m)];assert len(r)==1; a[i,j]=int(r.PAT.iloc[0])+2*int(r.PC.iloc[0])
 colors=['#e6e7e9','#e69f00','#0072b2','#a64d79'];ax.imshow(a,aspect='auto',cmap=ListedColormap(colors),norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4));ax.set(yticks=np.arange(len(donors)),yticklabels=donors,xticks=np.arange(len(conditions)),xticklabels=['WB','Fresh']+[str(m) for _,m in conditions[2:]],ylabel='Donor',xlabel='Month');ax.set_xticks(np.arange(-.5,len(conditions),1),minor=True);ax.set_yticks(np.arange(-.5,len(donors),1),minor=True);ax.grid(which='minor',color='white',lw=.6);ax.axvline(1.5,color='black',lw=1);ax.axvline(11.5,color='black',lw=1);ax.text(.5,-.09,'',transform=ax.transAxes)
 for x0,x1,s in [(0,1,'Baseline'),(2,11,'−20°C'),(12,21,'−80°C')]: ax.text((x0+x1)/2,-1.05,s,ha='center',va='center',fontsize=11)
 ax.legend(handles=[Patch(facecolor=c,label=s) for c,s in zip(colors,['Neither','PAT','PC','Both'])],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=4,frameon=False);save(fig,'Figure_S2')
print('Numerical figure reconstruction complete.')
