import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[k]="1"
from pathlib import Path
import sys,itertools,json
import numpy as np,pandas as pd
from scipy.stats import rankdata, f, chi2
from scipy.optimize import minimize_scalar
from statsmodels.stats.multitest import multipletests
P=Path(sys.argv[1]).resolve(); M=P/'PRP_nested_LODO'; R=P/'reference_results'; O=Path(sys.argv[2]).resolve(); O.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(M)); import run_nested_lodo as n
read=lambda s:pd.read_csv(R/(s+'.csv'))
# All 72 ICC estimates; exact F intervals for unadjusted, deterministic donor bootstrap for adjusted
rng=np.random.Generator(np.random.PCG64(20261202));ix=rng.integers(0,11,(5000,11));b=read('S19 ICC');iccs=[]
for _,r in b.iterrows():
 g=n.GF.index(r.GF);t=n.TEMPS.index(r.Temp);x=n.Y[:,g,t,:].copy()
 if r.Period=='Including reference': x=np.column_stack([n.G0[:,g],x])
 elif r.Period.startswith('Early'):x=x[:,:6]
 elif r.Period.startswith('Late'):x=x[:,6:]
 if r.Scale=='raw':x=np.exp(x)
 k=x.shape[1];msb=k*x.mean(1).var(ddof=1)
 if int(r.Month_adjusted):
  z=x[ix];mb=k*z.mean(2).var(1,ddof=1);er=z-z.mean(2,keepdims=True)-z.mean(1,keepdims=True)+z.mean((1,2),keepdims=True);mw=(er**2).sum((1,2))/(10*(k-1));v=np.maximum(0,(mb-mw)/(mb+(k-1)*mw));lo,hi=np.quantile(v,[.025,.975]);method='Independent 5000-draw bootstrap; seed 20261202'
 else:
  mw=((x-x.mean(1,keepdims=True))**2).sum()/(11*(k-1));ratio=msb/mw;low=ratio/f.ppf(.975,10,11*(k-1));high=ratio/f.ppf(.025,10,11*(k-1));lo,hi=[max(0,(q-1)/(q+k-1)) for q in (low,high)];method='Exact F interval'
 iccs.append([r.GF,r.Temp,r.Period,r.Scale,r.Month_adjusted,r.CI_low,r.CI_high,lo,hi,method])
ic=pd.DataFrame(iccs,columns=['GF','Temp','Period','Scale','Adjusted','Original_low','Original_high','Rerun_low','Rerun_high','Method']);ic.to_csv(O/'icc_intervals_rerun.csv',index=False);un=ic[ic.Adjusted==0];print('ICC exact F CI max difference',max(abs(un.Original_low-un.Rerun_low).max(),abs(un.Original_high-un.Rerun_high).max()));ad=ic[ic.Adjusted==1];print('ICC adjusted new seed max CI difference',max(abs(ad.Original_low-ad.Rerun_low).max(),abs(ad.Original_high-ad.Rerun_high).max()))
# 100,000 independent permutation replicates, plus-one; Holm within factor
rng=np.random.Generator(np.random.PCG64(20261202));sp=[]; b=read('S20 Spearman');perms=np.argsort(rng.random((100000,11)),axis=1)
for _,r in b.iterrows():
 g=n.GF.index(r.GF);j=n.MONTHS.index(r.Month);x=rankdata(n.Y[:,g,0,j]);y=rankdata(n.Y[:,g,1,j]);x-=x.mean();y-=y.mean();den=np.linalg.norm(x)*np.linalg.norm(y);rho=x@y/den;p=(np.count_nonzero(abs(y[perms]@x/den)>=abs(rho)-1e-12)+1)/100001;sp.append([r.GF,r.Month,rho,r.p_permutation,p,r.p_Holm])
s=pd.DataFrame(sp,columns=['GF','Month','Rho','Original_permutation_p','New_permutation_p','Original_Holm']);s['New_Holm']=s.groupby('GF')['New_permutation_p'].transform(lambda x:multipletests(x,method='holm')[1]);s.to_csv(O/'spearman_permutation_rerun.csv',index=False);print('Spearman significant decisions changed',sum((s.Original_Holm<.05)!=(s.New_Holm<.05)))
# final curve profile; independent balanced OLS with d>=0, exact fixed-r profiles
best,_=n.tune(n.X,n.Y);a,_,z,tr=n.preproc(n.X,n.Y,n.X);model=n.reg(n.GRID[best],11).fit(a,z);scores=model.predict(a)*tr[3];t=np.array(n.MONTHS,float);t0=t-t.mean();sc=scores-scores.mean();
def profile(y,s,r):
 s0=s-s.mean(); early=np.log(-np.expm1(-r*t)) if np.isfinite(r) else np.zeros(10);v=y-early; slope=np.sum(s0*v.mean(1))/np.sum(s0**2) if np.sum(s0**2)>1e-20 else 0; d=max(0,-np.dot(t0,v.mean(0))/np.sum(t0**2));g0=v.mean()-slope*s.mean()+d*t.mean();err=y-(g0+slope*s[:,None]+early-d*t);return g0,slope,d,np.sqrt(np.mean(err**2))
pf=[];b=read('S29 Curve profile')
for _,r in b.iterrows():
 g=n.GF.index(r.GF);k=n.TEMPS.index(r.Temp);vals=profile(n.Y[:,g,k,:],scores,float(r.Fixed_r));pf.append([r.GF,r.Temp,r.Fixed_r,*vals])
pf=pd.DataFrame(pf,columns=['GF','Temp','Fixed_r','g0','g1','d','Training_RMSE']);pf.to_csv(O/'curve_profile_rerun.csv',index=False);print('Curve profile max RMSE difference',max(abs(pf.Training_RMSE-b.Training_RMSE)))
# Conditional bootstrap on fixed BPP scores; efficient one-dimensional optimization of balanced time residuals.
# r at the saturated plateau is numerically arbitrary. Use a fixed grid and refine locally rather than reuse unstable optimizer endpoints.
rng=np.random.Generator(np.random.PCG64(20261202));indices=rng.integers(0,11,(2000,11));grid=np.geomspace(1e-6,100,160);curves=[]
for g,k in itertools.product(range(3),range(2)):
 yy=n.Y[:,g,k,:]; samples=yy[indices]; means=samples.mean(1); centered=means-means.mean(1,keepdims=True); early=np.log(-np.expm1(-grid[:,None]*t));ec=early-early.mean(1,keepdims=True);v=centered[:,None,:]-ec[None,:,:];ds=np.maximum(0,-(v@t0)/np.sum(t0*t0));loss=((v+ds[:,:,None]*t0)**2).sum(2);bestgrid=np.argmin(loss,axis=1);pars=[]
 for z,i in enumerate(bestgrid):
  y=samples[z];s=scores[indices[z]]
  def obj(logr):
   e=np.log(-np.expm1(-np.exp(logr)*t));r0=means[z]-e;r0=r0-r0.mean();d=max(0,-np.dot(r0,t0)/np.dot(t0,t0));return np.sum((r0+d*t0)**2)
  lo=np.log(grid[max(0,i-1)]);hi=np.log(grid[min(len(grid)-1,i+1)]);res=minimize_scalar(obj,bounds=(lo,hi),method='bounded',options={'xatol':1e-5,'maxiter':500});assert res.success;r=float(np.exp(res.x));v=profile(y,s,r);pars.append([v[0],v[1],r,v[2]])
 assert np.isfinite(pars).all();ci=np.quantile(pars,[.025,.975],axis=0);curves.append([n.GF[g],n.TEMPS[k],*ci[0],*ci[1]])
cc=pd.DataFrame(curves,columns=['GF','Temp','g0_low','g1_low','r_low','d_low','g0_high','g1_high','r_high','d_high']);cc.to_csv(O/'curve_conditional_bootstrap_rerun.csv',index=False);print('Conditional curve bootstrap 2,000 draws per stratum completed; new random seed and 1-D profiled optimizer; intervals generated for statistical lock.')

# Adopt the new random-stream results while retaining verified point estimates.
b=read('S19 ICC'); assert len(b)==len(ic)==72
for i in b.index[b.Month_adjusted==1]:
 b.loc[i,['CI_low','CI_high','CI_method']]=[ic.loc[i,'Rerun_low'],ic.loc[i,'Rerun_high'],'5000 donor bootstrap percentile; PCG64 seed 20261202']
b.to_csv(O/'S19 ICC.csv',index=False)
b=read('S20 Spearman');s=pd.read_csv(O/'spearman_permutation_rerun.csv');assert np.allclose(b.Spearman_rho,s.Rho,rtol=0,atol=1e-12)
b['p_permutation']=s.New_permutation_p;b['p_Holm']=s.New_Holm;b.to_csv(O/'S20 Spearman.csv',index=False)
b=read('S27 GFP parameters');assert list(zip(b.GF,b.Temp))==list(zip(cc.GF,cc.Temp))
for par in ['g0','g1','r','d']:
 for side in ['low','high']:b[par+'_CI_'+side]=cc[par+'_'+side]
b.to_csv(O/'S27 GFP parameters.csv',index=False)
# Recompute all fixed OOF bootstrap intervals from the regenerated predictions, retaining original seed.
oof=pd.read_csv(M/'OOF_predictions.csv',float_precision='round_trip');assert len(oof)==660 and not oof.duplicated(['Donor','Growth factor','Temperature','Month']).any();pred=np.empty((11,6,3,2,10));obs=np.empty_like(n.Y)
for i,g,k in itertools.product(range(11),range(3),range(2)):
 d=oof[(oof.Donor==i+1)&(oof['Growth factor']==n.GF[g])&(oof.Temperature==n.TEMPS[k])].set_index('Month').loc[n.MONTHS];obs[i,g,k]=d.Observed_log;pred[i,:,g,k,:]=d[n.MODELS].to_numpy().T
assert np.allclose(obs,n.Y,rtol=0,atol=1e-12)
idx=np.random.Generator(np.random.PCG64(20261126)).integers(0,11,(5000,11));rows=[];pairs=[]
for j,model in enumerate(n.MODELS):
 for g,k in [(None,None)]+list(itertools.product(range(3),range(2))):
  yy=n.Y if g is None else n.Y[:,g,k,:];pp=pred[:,j] if g is None else pred[:,j,g,k,:];e=(pp-yy).reshape(11,-1);mse=(e**2).mean(1);boots=np.sqrt(mse[idx].mean(1));bias=e.mean(1)[idx].mean(1);gf='Pooled' if g is None else n.GF[g];temp='Both' if k is None else str(n.TEMPS[k]);rows.append([model,gf,temp,*np.quantile(boots,[.025,.975]),*np.quantile(bias,[.025,.975])])
  for ref in [1,2,4]:
   if j==ref:continue
   pp0=pred[:,ref] if g is None else pred[:,ref,g,k,:];mse0=((pp0-yy).reshape(11,-1)**2).mean(1);pairs.append([model,n.MODELS[ref],gf,temp,np.sqrt(mse.mean())-np.sqrt(mse0.mean()),*np.quantile(boots-np.sqrt(mse0[idx].mean(1)),[.025,.975])])
keys=['Model','Growth factor','Temperature'];cols=['RMSE_CI_low','RMSE_CI_high','Bias_CI_low','Bias_CI_high'];met=read('S30 Model metrics');new=pd.DataFrame(rows,columns=keys+cols);merged=met[keys].merge(new,on=keys,validate='one_to_one');assert np.max(abs(merged[cols].to_numpy()-met[cols].to_numpy()))<1e-12
met[cols]=merged[cols];met.to_csv(O/'S30 Model metrics.csv',index=False);keys2=['Model','Reference','Growth factor','Temperature'];cols2=['Delta_RMSE','CI_low','CI_high'];pair=pd.DataFrame(pairs,columns=keys2+cols2);old=read('S31 Paired bootstrap');pair=old[keys2].merge(pair,on=keys2,validate='one_to_one');assert np.max(abs(pair[cols2].to_numpy()-old[cols2].to_numpy()))<1e-12;pair.to_csv(O/'S31 Paired bootstrap.csv',index=False)
# Exact paired donor flag permutations: no random seed required.
b=read('S14C Paired flag tests');F=pd.read_csv(P/'local_inputs/flag_raw.csv');F=F[F.Condition.astype(str).isin(['-20','-80'])];p=[]
for flag in ['PAT','PC','Any']:
 a=F.groupby(['Donor','Condition'])[flag].mean().unstack();delta=a.iloc[:,0]-a.iloc[:,1];null=np.array(list(itertools.product([-1,1],repeat=11)))@delta.to_numpy();p.append(np.mean(abs(null)>=abs(delta.sum())-1e-10))
assert np.allclose(p,b['Exact p'],rtol=0,atol=1e-12);assert np.allclose(multipletests(p,method='holm')[1],b['Holm p'],rtol=0,atol=1e-12);b.to_csv(O/'S14C Paired flag tests.csv',index=False)
import hashlib,platform,scipy,sklearn,statsmodels
files=[M/'baseline.csv',M/'longitudinal.csv',M/'OOF_predictions.csv',M/'run_nested_lodo.py',P/'local_inputs/flag_raw.csv']+[R/(s+'.csv') for s in ['S27 GFP parameters','S19 ICC','S20 Spearman','S30 Model metrics','S31 Paired bootstrap','S14C Paired flag tests']]
meta={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'statsmodels':statsmodels.__version__,'rng':'PCG64','quantile':'linear','seed_oof':20261126,'seed_icc':20261202,'seed_spearman':20261202,'seed_gfp':20261202,'n_oof_boot':5000,'n_icc_boot':5000,'n_gfp_boot':2000,'n_spearman_perm':100000,'flag_sign_flips':2048,'input_sha256':{str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
(O/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n');print('PASS: 42 OOF metric CIs, 105 paired contrasts, 72 ICC rows, 30 Spearman tests, 3 exact flag tests, 12000 GFP bootstrap fits')
