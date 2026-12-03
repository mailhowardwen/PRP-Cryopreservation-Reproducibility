"""Rebuild core longitudinal and held-out prediction plots from published supplementary numerical tables.
The original approved publication plots may have different typography/layout.
See make_remaining_figures.py for additional numerical plots.
"""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent;O=P/'audit_figures';O.mkdir(exist_ok=True);I=P/'local_inputs';R=P/'reference_results';M=P/'PRP_nested_LODO';
plt.rcParams.update({'font.family':'Noto Serif CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':True,'axes.unicode_minus':True,'figure.dpi':300})
colors={-20:'#1f77b4',-80:'#d95f02'};mks={-20:'o',-80:'s'};months=[0,1,2,3,4,5,6,7,8,9,12]
Z=pd.read_csv(I/'platelet_long.csv');L=pd.read_csv(M/'longitudinal.csv');B=pd.read_csv(I/'baseline_full.csv');C=pd.read_csv(R/'S17 GF contrasts.csv');Cp=pd.read_csv(R/'S12 Platelet contrasts.csv')
def save(fig,name):fig.savefig(O/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def curves(data,contr,out,normalize,ax):
 vals={}
 for t in [-20,-80]:
  a=pd.concat([data[data.Temp==0],data[data.Temp==t]]).pivot(index='Donor',columns='Month',values='Value')[months];
  if normalize:a=a.div(a[0],axis=0)
  mean=a.mean();sem=a.sem();vals[t]=(mean,sem);ax.plot(months,mean,color=colors[t],marker=mks[t],linestyle='-' if t==-20 else '--',ms=3,label=f'{t}°C');ax.fill_between(months,(mean-sem).to_numpy(float),(mean+sem).to_numpy(float),color=colors[t],alpha=.14)
 if normalize:ax.axhline(1,color='gray',ls=':',lw=.9)
 lo=min((a-b).min() for a,b in vals.values());hi=max((a+b).max() for a,b in vals.values());span=max(hi-lo,1e-3);pad=span*.075
 for m in months[1:]:
  endpoints=[]
  for t in [-20,-80]:
   p=float(contr.loc[(contr.Temp_A==t)&(contr.Month_A==m)&(contr.Temp_B==0),'p_Holm'].iloc[0]);a,b=vals[t];y=a[m]+b[m]+pad
   if p<.05:ax.text(m,y,'**' if p<.001 else '*',ha='center',va='bottom',color=colors[t],fontsize=9);y+=pad
   endpoints.append(y)
  p=float(contr.loc[(contr.Temp_A==-20)&(contr.Month_A==m)&(contr.Temp_B==-80),'p_Holm'].iloc[0]);
  if p<.05:
   y=max(endpoints)+pad;ax.plot([m-.12,m+.12],[y,y],color='black',lw=.7);ax.text(m,y+pad*.2,'##' if p<.001 else '#',ha='center',fontsize=9)
 ax.set_ylim(lo-span*.11,hi+span*.36);ax.set_xticks(months);ax.set_xlabel('Month');ax.set_ylabel('Normalized concentration (Month 0 = 1)' if normalize else out);ax.legend(loc='best',frameon=True,fontsize=8)
for label in ['PLT','MPV','PDW','P-LCR']:
 fig,ax=plt.subplots(figsize=(6.2,3.8));curves(Z[Z.Outcome==label],Cp[Cp.Outcome==label],label,False,ax);save(fig,'Figure_1_'+label)
fig=plt.figure(figsize=(12.4,7.6),layout='constrained'); gs=fig.add_gridspec(2,4); axes=[fig.add_subplot(gs[0,:2]),fig.add_subplot(gs[0,2:]),fig.add_subplot(gs[1,1:3])]
for j,g in enumerate(['PDGF-AB','EGF','TGF-β1']):
 df=L[L.GF==g].rename(columns={'Concentration':'Value'});df=pd.concat([df,pd.DataFrame({'Donor':B.Donor,'Temp':0,'Month':0,'Value':B[g]})]);ax=axes[j];curves(df,C[C.Outcome==g],g,True,ax);ax.text(.01,1.02,chr(65+j),transform=ax.transAxes,fontweight='bold');ax.set_title(g); # factor headings are panel identifiers
save(fig,'Figure_3')
# All six-stratum predicted vs observed plots, for figure revalidation
metrics=pd.read_csv(M/'Metrics.csv');pred=pd.read_csv(M/'OOF_predictions.csv')
for model,name in [('Nested GFP','Figure_5'),('PLT-only','Figure_S6'),('GF-only','Figure_S7')]:
 fig,ax=plt.subplots(3,2,figsize=(9,11),layout='constrained');
 for k,(g,t) in enumerate([(g,t) for g in ['PDGF-AB','EGF','TGF-β1'] for t in [-20,-80]]):
  a=ax.flat[k];d=pred[(pred['Growth factor']==g)&(pred.Temperature==t)];row=metrics[(metrics.Model==model)&(metrics['Growth factor']==g)&(metrics.Temperature.astype(str)==str(t))].iloc[0];x=d.Observed_log;y=d[model];lo=min(x.min(),y.min())-.05;hi=max(x.max(),y.max())+.05;a.scatter(x,y,s=12,c=d.Donor,cmap='tab20',alpha=.75);a.plot([lo,hi],[lo,hi],'k--',lw=1);a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Observed log concentration',ylabel='Predicted log concentration');a.text(.04,.96,f'{chr(65+k)}  {g}, {t}°C\nR² = {row.R2:.3f}\nRMSE = {row.RMSE_log:.3f}',transform=a.transAxes,va='top',fontsize=9);a.set_aspect('equal',adjustable='box')
 save(fig,name)
if __name__=='__main__':print('Audit figures generated in',O)
