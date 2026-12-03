"""Independent numerical audit of reported concentrations in the published supplementary workbook.
No correction of concentrations; no claim of verification of dilution factors.
Run from any directory: python verify_core.py
"""
from pathlib import Path
import itertools,json
import numpy as np,pandas as pd
from scipy.stats import norm,spearmanr,f
from scipy.optimize import minimize_scalar
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
P=Path(__file__).resolve().parent; I=P/'local_inputs'; R=P/'reference_results'; M=P/'PRP_nested_LODO'; O=P/'audit_outputs';O.mkdir(exist_ok=True)
read=lambda path:pd.read_csv(path)
B=read(I/'baseline_full.csv'); L=read(M/'longitudinal.csv'); Z=read(I/'platelet_long.csv'); F=read(I/'flag_raw.csv'); S=read(I/'subjects.csv'); results=[]
def check(name,actual,reference,tol=1e-8):
 a=np.asarray(actual,dtype=float); b=np.asarray(reference,dtype=float);diff=float(np.max(np.abs(a-b))); results.append(dict(test=name,n=a.size,max_abs_diff=diff,tolerance=tol,status='PASS' if diff<=tol else 'REVIEW'));return diff
# exact input equality and refit output comparisons
for fname,ref in [('OOF_predictions','S24 OOF predictions'),('Metrics','S30 Model metrics'),('Donor_errors','S32 Donor errors'),('Paired_bootstrap','S31 Paired bootstrap'),('Fold_audit','S23 Fold audit'),('Inner_tuning','S25 Inner tuning'),('Curve_parameters','S28 Fold curve parameters')]:
 a=read(M/(fname+'.csv'));b=read(R/(ref+'.csv')); assert a.shape==b.shape,(fname,a.shape,b.shape)
 for col in a.select_dtypes('number').columns:
  if col in b:check(fname+' / '+col,a[col],b[col],1e-7)
# explicit matrix REML GLS profile. Random intercept covariance V= sigma²(I+lambda J).
months=[1,2,3,4,5,6,7,8,9,12]; conditions=[(0,0)]+[(t,m) for t in [-20,-80] for m in months]; lookup={c:i for i,c in enumerate(conditions)}
def fit(d,log):
 x=np.eye(21)[[lookup[t,m] for t,m in zip(d.Temp,d.Month)]]; y=np.log(d.Value.to_numpy()) if log else d.Value.to_numpy(float); n=len(y);k=x.shape[1]; groups=[np.where(d.Donor.to_numpy()==i)[0] for i in sorted(d.Donor.unique())]
 def prof(loglam,ret=False):
  l=np.exp(loglam); wx=x.copy(); wy=y.copy();ld=0
  for ix in groups:
   a=l/(1+len(ix)*l);wx[ix]-=a*x[ix].sum(axis=0);wy[ix]-=a*y[ix].sum();ld+=np.log1p(len(ix)*l)
  xx=x.T@wx;inv=np.linalg.inv(xx);beta=inv@(x.T@wy);r=y-x@beta;ss=r@r
  for ix in groups:ss-=l/(1+len(ix)*l)*r[ix].sum()**2
  s=ss/(n-k);v=(n-k)*np.log(s)+ld+np.linalg.slogdet(xx)[1]
  return (beta,inv*s,l*s,s) if ret else v
 opt=minimize_scalar(prof,bounds=(-25,20),method='bounded',options={'xatol':1e-12});beta,cov,var,res=prof(opt.x,True)
 rows=[]
 for family,pairs in [('vs baseline',[(a,(0,0)) for a in conditions[1:]]),('between temperatures',[((-20,m),(-80,m)) for m in months])]:
  tmp=[]
  for a,b in pairs:
   c=np.eye(21)[lookup[a]]-np.eye(21)[lookup[b]];est=c@beta;se=np.sqrt(c@cov@c);p=2*norm.sf(abs(est/se)); lo,hi=est-1.959963984540054*se,est+1.959963984540054*se;tmp.append([family,*a,*b,est,se,*((np.exp(est),np.exp(lo),np.exp(hi)) if log else (est,lo,hi)),p])
  holm=multipletests([r[-1] for r in tmp],method='holm')[1];rows.extend([r+[h] for r,h in zip(tmp,holm)])
 return pd.DataFrame(rows,columns=['Family','Temp_A','Month_A','Temp_B','Month_B','Estimate_model_scale','SE_model_scale','Estimate_reported','CI_low','CI_high','p_raw','p_Holm']),var,res
primary=[]; flags=[]; sens=[]
G=L.rename(columns={'Concentration':'Value'});gfs=list(B.columns[-3:]);
for g in gfs:
 gg=G[G.GF==g][['Donor','Temp','Month','Value']];gg=pd.concat([pd.DataFrame({'Donor':B.Donor,'Temp':0,'Month':0,'Value':B[g]}),gg],ignore_index=True)
 for label,df in [('All',gg)]+([('Exclude flagged observation',gg[~((gg.Donor==2)&(gg.Temp==-20)&(gg.Month==12))]),('Exclude donor 2',gg[gg.Donor!=2])] if g=='TGF-β1' else []):
  a,_,_=fit(df,True);a.insert(0,'Scenario',label);a.insert(0,'Outcome',g);(primary if label=='All' else sens).append(a)
for out,d in Z.groupby('Outcome'):
 for label,df in [('All',d),('Unflagged',d[d.Flag=='none'])]:
  a,_,_=fit(df,False);a.insert(0,'Scenario',label);a.insert(0,'Outcome',out);(primary if label=='All' else flags).append(a)
keys=['Outcome','Temp_A','Month_A','Temp_B','Month_B'];m=pd.concat(primary,ignore_index=True);m.to_csv(O/'mixed_primary.csv',index=False)
for ref in ['S12 Platelet contrasts','S17 GF contrasts']:
 b=read(R/(ref+'.csv'));a=b[keys].merge(m,on=keys); assert len(a)==len(b)
 for c in ['Estimate_model_scale','SE_model_scale','p_Holm']:check(ref+' '+c,a[c],b[c],2e-5)
# compare sensitivity tables by matching condition keys, not row order
s=pd.concat(sens,ignore_index=True);s.to_csv(O/'GF_sensitivity.csv',index=False);b=read(R/'S18 GF sensitivity contrasts.csv');a=b[keys+['Scenario']].merge(s,on=keys+['Scenario']);
if len(a)==len(b):
 for c in ['Estimate_model_scale','SE_model_scale','p_Holm']:check('GF sensitivity '+c,a[c],b[c],2e-5)
else: results.append(dict(test='GF sensitivity scenario label matching',n=len(a),status='REVIEW'))
a=pd.concat(flags,ignore_index=True);a.to_csv(O/'Flag_excluded_contrasts.csv',index=False);b=read(R/'S14E Comparison.csv').rename(columns={'Temp A':'Temp_A','Month A':'Month_A','Temp B':'Temp_B','Month B':'Month_B'});a=b[keys].merge(a,on=keys);check('Flag exclusion estimates',a.Estimate_model_scale,b['Unflagged estimate'],2e-5);check('Flag exclusion Holm p',a.p_Holm,b['Unflagged Holm p'],2e-5)
# ICC point estimates and exact F CIs, month-adjusted estimates using two-way residual MS.
rows=[];b=read(R/'S19 ICC.csv')
for _,r in b.iterrows():
 g,t,period,scale,adj=r[['GF','Temp','Period','Scale','Month_adjusted']];v=G[(G.GF==g)&(G.Temp==t)].pivot(index='Donor',columns='Month',values='Value');
 if period=='Including reference':v.insert(0,0,B.set_index('Donor')[g]);
 elif period.startswith('Early'):v=v.loc[:,[1,2,3,4,5,6]]
 elif period.startswith('Late'):v=v.loc[:,[7,8,9,12]]
 x=v.to_numpy(float);x=np.log(x) if scale=='log' else x;n,k=x.shape; msb=k*np.var(x.mean(axis=1),ddof=1);msw=np.sum((x-x.mean(axis=1,keepdims=True))**2)/(n*(k-1))
 if int(adj):msw=np.sum((x-x.mean(axis=1,keepdims=True)-x.mean(axis=0,keepdims=True)+x.mean())**2)/((n-1)*(k-1))
 icc=max(0,(msb-msw)/(msb+(k-1)*msw));rows.append(icc)
check('ICC all point estimates',rows,b.ICC,1e-8)
# Spearman coefficients (permutation p and bootstrap seeds not reconstructed here)
b=read(R/'S20 Spearman.csv');a=[]
for _,r in b.iterrows():
 v=G[(G.GF==r.GF)&(G.Month==r.Month)].pivot(index='Donor',columns='Temp',values='Value');a.append(spearmanr(v[-20],v[-80]).statistic)
check('Spearman coefficients',a,b.Spearman_rho)
# descriptive PCA
x=np.log(L.Concentration).groupby([L.Donor,L.GF]).mean().unstack()[gfs].to_numpy(); x=(x-x.mean(0))/x.std(0);p=PCA().fit(x);check('PCA variance',p.explained_variance_ratio_,read(R/'S21 PCA variance.csv').Explained_variance)
check('PCA absolute eigenvector coefficients',abs(p.components_.T),abs(read(R/'S21 PCA loadings.csv').set_index('GF').loc[gfs].to_numpy()),1e-8)
# CBC recovery & removal and purity
v=S.iloc[:11];wbc=v.iloc[:,4];rbc=v.iloc[:,5];plt=v.iloc[:,3];wb=v.iloc[:,6];pp=v.iloc[:,7];pw=v.iloc[:,8];pr=v.iloc[:,9];pv=v.iloc[:,10];
for name,calc,idx in [('Recovery',pp*pv/plt/wb*100,11),('Concentration factor',pp/plt,12),('Purity',pp/(pp+pw+1000*pr)*100,13),('WBC removal',(1-pw*pv/wbc/wb)*100,14),('RBC removal',(1-pr*pv/rbc/wb)*100,15),('Yield',pp*pv/1000,16)]:check(name,calc,v.iloc[:,idx])
# ELISA checks limited to the reported summary statistics.
# Full technical duplicate measurements are not part of the published numerical input.
qc=read(R/'S1B Controls.csv')
check('S1B within-run CV arithmetic',qc['Pooled within SD']/qc['Grand mean']*100,qc['Intra-assay CV (%)'])
check('S1B between-run CV arithmetic',qc['Run-mean SD']/qc['Grand mean']*100,qc['Inter-assay CV (%)'])
print('ELISA summary arithmetic checked; full-run technical precision is outside this reproduction scope.')
# flag counts exact and permutation
bb=F[F.Condition.astype(str).isin(['-20','-80'])].copy();check('Flag total PAT PC Both Any',bb[['PAT','PC','Both','Any']].sum(),[17,10,1,26]); p=[]
for flag in ['PAT','PC','Any']:
 tab=bb.groupby(['Donor','Condition'])[flag].mean().unstack();delta=tab.iloc[:,0]-tab.iloc[:,1];null=np.array(list(itertools.product([-1,1],repeat=11)))@delta.to_numpy();p.append(np.mean(abs(null)>=abs(delta.sum())-1e-10))
check('Flag permutation p',p,read(R/'S14C Paired flag tests.csv')['Exact p']);check('Flag Holm p',multipletests(p,method='holm')[1],read(R/'S14C Paired flag tests.csv')['Holm p'])
res=pd.DataFrame(results);res.to_csv(O/'verification.csv',index=False);print(res.groupby('status').size());print(res[res.status!='PASS'].to_string(index=False));print('Core checks complete; resampling and reduced-cohort refits are evaluated by separate scripts.')
