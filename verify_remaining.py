"""Additional deterministic model and descriptive audits; no data mutation."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.stats import chi2,norm
from scipy.optimize import minimize_scalar
P=Path(__file__).resolve().parent;I=P/'local_inputs';R=P/'reference_results';M=P/'PRP_nested_LODO';O=P/'audit_outputs'
read=lambda path:pd.read_csv(path);B=read(I/'baseline_full.csv');Z=read(I/'platelet_long.csv');L=read(M/'longitudinal.csv');G=L.rename(columns={'Concentration':'Value'});months=[1,2,3,4,5,6,7,8,9,12];conditions=[(0,0)]+[(t,m) for t in [-20,-80] for m in months];lookup={c:i for i,c in enumerate(conditions)}
def gls(d,log=False,flag=False):
 x=np.eye(21)[[lookup[t,m] for t,m in zip(d.Temp,d.Month)]];x=np.column_stack([x,(d.Flag!='none').astype(int)]) if flag else x;y=d.Value.to_numpy(float);y=np.log(y) if log else y;n,k=x.shape;groups=[np.where(d.Donor.to_numpy()==i)[0] for i in sorted(d.Donor.unique())]
 def profile(a,ret=False):
  lam=np.exp(a);wx=x.copy();wy=y.copy();ld=0
  for ix in groups:
   c=lam/(1+len(ix)*lam);wx[ix]-=c*x[ix].sum(0);wy[ix]-=c*y[ix].sum();ld+=np.log1p(len(ix)*lam)
  xx=x.T@wx;inv=np.linalg.inv(xx);b=inv@(x.T@wy);r=y-x@b;ss=r@r
  for ix in groups:ss-=lam/(1+len(ix)*lam)*r[ix].sum()**2
  s=ss/(n-k);return (b,inv*s,lam*s,s) if ret else (n-k)*np.log(s)+ld+np.linalg.slogdet(xx)[1]
 sol=minimize_scalar(profile,bounds=(-25,20),method='bounded',options={'xatol':1e-12});return profile(sol.x,True)
E=np.eye(21);allb=E[1:]-E[0];t1=E[1:11]-E[0];t2=E[11:]-E[0];td=E[1:11]-E[11:];inter=td[1:]-td[0];rows=[]
for g in list(B.columns[-3:])+list(Z.Outcome.unique()):
 gf=g in B.columns[-3:];d=Z[Z.Outcome==g] if not gf else pd.concat([G[G.GF==g][['Donor','Temp','Month','Value']],pd.DataFrame({'Donor':B.Donor,'Temp':0,'Month':0,'Value':B[g]})]);sc=[('All',d)]+([('Exclude flagged observation',d[~((d.Donor==2)&(d.Temp==-20)&(d.Month==12))]),('Exclude donor 2',d[d.Donor!=2])] if g=='TGF-β1' else [])
 for label,dd in sc:
  b,v,vd,vr=gls(dd,gf);p=[]
  for c in [allb,t1,t2,td,inter]:z=c@b;p.append(chi2.sf(z@np.linalg.solve(c@v@c.T,z),len(c)))
  rows.append([g,label,vd,vr,*p])
cols=['Outcome','Scenario','Donor_variance','Residual_variance','All_vs_baseline_p','Minus20_vs_baseline_p','Minus80_vs_baseline_p','Any_temperature_difference_p','Interaction_p'];a=pd.DataFrame(rows,columns=cols);a.to_csv(O/'omnibus_rerun.csv',index=False);ref=read(R/'S13 Omnibus.csv');m=ref.merge(a,on=['Outcome','Scenario'],suffixes=('_ref','_rerun')); print('Omnibus rows:',len(m),'p significance changes:',sum(np.sum((m[c+'_ref']<.05)!=(m[c+'_rerun']<.05)) for c in cols[4:]))
fa=[]
for g,d in Z.groupby('Outcome'):
 b,v,_,_=gls(d,flag=True);se=np.sqrt(v[-1,-1]);fa.append([g,b[-1],se,b[-1]-1.95996398454*se,b[-1]+1.95996398454*se,2*norm.sf(abs(b[-1]/se))])
fa=pd.DataFrame(fa,columns=['Outcome','Adjusted flag coefficient','SE','CI low','CI high','Raw p']);fa.to_csv(O/'flag_association_rerun.csv',index=False);r=read(R/'S14F Flag association.csv').merge(fa,on='Outcome',suffixes=('_ref','_rerun'));print('Flag association max coeff diff',abs(r['Adjusted flag coefficient_ref']-r['Adjusted flag coefficient_rerun']).max())
cv=L.groupby(['GF','Temp','Month']).Concentration.agg(['mean','std']);cv['CV_pct']=cv['std']/cv['mean']*100;cv.to_csv(O/'interindividual_CV.csv');print(cv.groupby(['GF','Temp']).CV_pct.agg(['min','max']))
# Full-data descriptive GFP refit, predictor correlations, all from nested pipeline
ref=read(R/'S27 GFP parameters.csv');a=read(M/'Final_curve_refit.csv');a=a[a.Model=='Nested GFP'].rename(columns={'Growth factor':'GF','Temperature':'Temp'});d=ref.merge(a,on=['GF','Temp'],suffixes=('_ref','_rerun'));print('GFP final refit max abs amplitude coefficient difference',max(abs(d.g0_ref-d.g0_rerun).max(),abs(d.g1_ref-d.g1_rerun).max()));print('r saturation differs by optimizer endpoint, not an identifiable quantity')
