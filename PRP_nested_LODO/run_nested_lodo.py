"""Revision analysis: training-fold-local PCA + nested LODO BPP selection, GFP and benchmarks.
Internal module invoked by run_all.py; baseline.csv and longitudinal.csv are generated from the designated supplementary workbook.
"""
from pathlib import Path
import itertools, warnings, json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,Lasso,ElasticNet
from sklearn.metrics import r2_score
from sklearn.exceptions import ConvergenceWarning
import sklearn, scipy
P=Path(__file__).resolve().parent
DONORS=np.arange(1,12); GF=['PDGF-AB','EGF','TGF-β1']; TEMPS=[-20,-80]; MONTHS=[1,2,3,4,5,6,7,8,9,12]
MODELS=['Mean','PLT-only','GF-only','PLT+GF','Nested GFP','Direct PLT curve']
# Fixed revision-analysis grid, standardized predictors and PC1 target.
GRID=[('Ridge',a,0.) for a in [0.001,0.01,0.03,0.1,0.3,1,3,10]]+ [('LASSO',a,1.) for a in [0.001,0.01,0.03,0.1,0.3,0.6,1.]] + [('Elastic net',a,l) for a,l in itertools.product([0.001,0.01,0.03,0.1,0.3,0.6,1.],[0.2,0.5,0.8])]
B=pd.read_csv(P/'baseline.csv').set_index('Donor').loc[DONORS]
L=pd.read_csv(P/'longitudinal.csv'); L=L.sort_values(['Donor','GF','Temp','Month']);
assert len(L)==660 and not L.duplicated(['Donor','GF','Temp','Month']).any() and (L.Concentration>0).all()
assert set(L.Donor)==set(DONORS) and set(L.Month)==set(MONTHS)
X=B[['PLT0','MPV0','PDW0','PLCR0']].to_numpy(float); X[:,0]=np.log(X[:,0]);
Y=np.empty((11,3,2,10))
for i,g,k in itertools.product(range(11),range(3),range(2)):
 s=L[(L.Donor==i+1)&(L.GF==GF[g])&(L.Temp==TEMPS[k])].set_index('Month').loc[MONTHS];Y[i,g,k]=np.log(s.Concentration)
G0=np.log(B[GF].to_numpy(float)); assert np.isfinite(Y).all() and np.isfinite(X).all()

def preproc(x, y, tx):
 # y: TRAINING donor outcomes only; no test outcomes in fitting.
 avg=y.mean(axis=(2,3)); ys=StandardScaler().fit(avg); z=ys.transform(avg)
 p=PCA(n_components=1,svd_solver='full').fit(z); sign=1 if p.components_.sum()>=0 else -1
 raw=p.transform(z)[:,0]*sign; sd=raw.std(ddof=0); assert sd>0
 xs=StandardScaler().fit(x)
 return xs.transform(x),xs.transform(tx),raw/sd,(ys,p,sign,sd,xs)

def target(y, tr):
 ys,p,sign,sd,_=tr; return p.transform(ys.transform(y.mean(axis=(2,3))))[:,0]*sign/sd

def reg(c,n):
 name,a,l=c
 if name=='Ridge': return Ridge(alpha=n*a)
 if name=='LASSO': return Lasso(alpha=a,max_iter=100000,tol=1e-10)
 return ElasticNet(alpha=a,l1_ratio=l,max_iter=100000,tol=1e-10)

def tune(x,y):
 # Each inner split fits its own PCA, outcome/feature standardization and regression.
 n=len(x); errors=np.zeros((len(GRID),n)); 
 for i in range(n):
  mask=np.arange(n)!=i; a,b,z,tr=preproc(x[mask],y[mask],x[[i]])
  obs=target(y[[i]],tr)[0]
  for j,c in enumerate(GRID):
   m=reg(c,len(a)).fit(a,z); errors[j,i]=(m.predict(b)[0]-obs)**2
 means=errors.mean(axis=1); best=int(np.argmin(means))
 return best,means

def curve_fit(scores,y):
 # Balanced repeated observations; profile g0 and g1 by OLS for each r,d.
 # Same GFP shape, log least squares, r in [1e-6,100], d>=0 (monthly units).
 n=len(scores); t=np.array(MONTHS,dtype=float); D=np.column_stack((np.ones(n*10),np.repeat(scores,10))); obs=y.ravel(); T=np.tile(t,n)
 pinv=np.linalg.pinv(D)
 def shape(r,d,T): return np.log(-np.expm1(-r*T))-d*T
 def resid(q):
  s=shape(np.exp(q[0]),q[1],T); b=pinv@(obs-s); return obs-s-D@b
 fits=[least_squares(resid,[np.log(r),d],bounds=([np.log(1e-6),0],[np.log(100),np.inf]),ftol=1e-11,xtol=1e-11,gtol=1e-11,max_nfev=1000) for r,d in [(0.2,.01),(2,.02),(10,.001),(40,.01)]]
 ok=[f for f in fits if f.success]; assert ok,'Curve fit failed'; f=min(ok,key=lambda f:np.sum(f.fun**2));r=float(np.exp(f.x[0]));d=float(f.x[1]); b=pinv@(obs-shape(r,d,T));
 return b,r,d,float(np.sqrt(np.mean(f.fun**2))),f.optimality, f.nfev

def outer(x,y,g0,test_x,test_g0):
 best,errs=tune(x,y); c=GRID[best];a,b,z,tr=preproc(x,y,test_x); m=reg(c,len(x)).fit(a,z); scores=m.predict(a); test_score=m.predict(b)[0]
 pred=np.empty((len(MODELS),3,2,10)); params=[]; bm=[]
 for g,k in itertools.product(range(3),range(2)):
  v=y[:,g,k,:]; pred[0,g,k]=v.mean(axis=0)
  for model,train,test in [(1,x[:,[0]],test_x[:,[0]]),(2,g0[:,[g]],test_g0[:,[g]]),(3,np.column_stack((x[:,0],g0[:,g])),np.column_stack((test_x[:,0],test_g0[:,g])))]:
   # Common donor slope + separate monthly intercepts; fit training data only.
   xc=train-train.mean(axis=0); yc=v-v.mean(axis=0)
   beta=np.linalg.lstsq(np.repeat(xc,10,axis=0),yc.ravel(),rcond=None)[0]
   pred[model,g,k]=v.mean(axis=0)+(test-train.mean(axis=0))@beta
   bm.append([MODELS[model],GF[g],TEMPS[k],*list(beta),float(np.linalg.cond(xc))])
  for j,s,ts in [(4,scores,test_score),(5,x[:,0],test_x[0,0])]:
   co,r,d,rmse,opt,nfev=curve_fit(s,v)
   t=np.array(MONTHS);pred[j,g,k]=co[0]+co[1]*ts+np.log(-np.expm1(-r*t))-d*t
   params.append([MODELS[j],GF[g],TEMPS[k],co[0],co[1],r,d,rmse,opt,nfev])
 ys,p,sign,sd,xs=tr
 audit={'model':c[0],'lambda':c[1],'l1_ratio':c[2],'inner_standardized_PC1_MSE':errs[best], 'PC1_var':p.explained_variance_ratio_[0], 'PC1_PDGF':p.components_[0,0]*sign,'PC1_EGF':p.components_[0,1]*sign,'PC1_TGF':p.components_[0,2]*sign,'training_PC1_SD':sd,'BPP_pred_standardized':test_score,'BPP_coef_lnPLT_std':m.coef_[0],'BPP_coef_MPV_std':m.coef_[1],'BPP_coef_PDW_std':m.coef_[2],'BPP_coef_PLCR_std':m.coef_[3], 'BPP_intercept_std':m.intercept_,'BPP_intercept_raw_PC1':float(sd*(m.intercept_-np.sum(m.coef_*xs.mean_/xs.scale_))), 'BPP_lnPLT_raw_PC1':float(sd*m.coef_[0]/xs.scale_[0]),'BPP_MPV_raw_PC1':float(sd*m.coef_[1]/xs.scale_[1]),'BPP_PDW_raw_PC1':float(sd*m.coef_[2]/xs.scale_[2]),'BPP_PLCR_raw_PC1':float(sd*m.coef_[3]/xs.scale_[3])}
 for j,name in enumerate(GF):
  audit[f'GF_training_logmean_{name}']=ys.mean_[j]; audit[f'GF_training_logsd_{name}']=ys.scale_[j]
 for j,name in enumerate(['lnPLT','MPV','PDW','PLCR']):
  audit[f'X_training_mean_{name}']=xs.mean_[j]; audit[f'X_training_sd_{name}']=xs.scale_[j]
 return pred,audit,tr,params,errs

def metrics(y,p):
 y=np.asarray(y).ravel();p=np.asarray(p).ravel();e=p-y; r=np.corrcoef(y,p)[0,1] if np.std(p)>0 else np.nan
 var=np.var(y)+np.var(p)+(y.mean()-p.mean())**2; ccc=2*np.mean((y-y.mean())*(p-p.mean()))/var
 slope,intercept=np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
 return [len(y),r2_score(y,p),np.sqrt(np.mean(e**2)),np.mean(abs(e)),r,ccc,intercept,slope,e.mean(),np.exp(np.sqrt(np.mean(e**2)))]

def main():
 pred=np.empty((11,len(MODELS),3,2,10));folds=[]; parameters=[]; tuning=[];check=[]
 for i in range(11):
  mask=np.arange(11)!=i; p,a,tr,par,errs=outer(X[mask],Y[mask],G0[mask],X[[i]],G0[[i]]);pred[i]=p
  a['Held_out_donor']=i+1; a['Training_donors']=','.join(map(str,DONORS[mask])); a['Observed_PC1_standardized']=target(Y[[i]],tr)[0]; folds.append(a)
  parameters.extend([[i+1,*z] for z in par]);tuning.extend([[i+1,*c,float(e)] for c,e in zip(GRID,errs)])
  # Adversarial outcome perturbation: train/test split independently rebuilt after replacing held-out future outcomes.
  modified=Y.copy();modified[i]+=5.;p2,*_=outer(X[mask],modified[mask],G0[mask],X[[i]],G0[[i]]);delta=float(np.max(abs(p-p2))); assert delta<1e-10;check.append([i+1,delta,'PASS'])
  print('fold',i+1,a['model'],a['lambda'],flush=True)
 assert np.isfinite(pred).all()
 names=['n_observations','R2','RMSE_log','MAE_log','Pearson_r','CCC','Calibration_intercept','Calibration_slope','Bias_pred_minus_obs','Error_factor']
 rows=[]; errors=[]; bci=[]; rng=np.random.default_rng(20261126); idx=rng.integers(0,11,(5000,11));
 for model,m in enumerate(MODELS):
  for g,k in [(None,None)]+list(itertools.product(range(3),range(2))):
   yy=Y if g is None else Y[:,g,k,:];pp=pred[:,model] if g is None else pred[:,model,g,k,:]; E=(pp-yy).reshape(11,-1); mse=np.mean(E**2,axis=1);boots=np.sqrt(mse[idx].mean(axis=1)); bias=E.mean(axis=1)[idx].mean(axis=1);
   row=[m,'Pooled' if g is None else GF[g],'Both' if k is None else TEMPS[k],*metrics(yy,pp),*np.quantile(boots,[.025,.975]),*np.quantile(bias,[.025,.975])];rows.append(row)
   # donor-level errors per stratum and total
   for i,e in enumerate(E): errors.append([m,'Pooled' if g is None else GF[g],'Both' if k is None else TEMPS[k],i+1,np.sqrt(np.mean(e**2)),np.mean(abs(e)),e.mean(),np.sum(e**2),np.sum(e**2)/np.sum(E**2)])
   # paired bootstrap on fixed OOF residuals; reference PLT-only and GFP, positive = candidate worse
   for ref in [1,2,4]:
    if model==ref: continue
    pp0=pred[:,ref] if g is None else pred[:,ref,g,k,:];mse0=np.mean((pp0-yy).reshape(11,-1)**2,axis=1); b=boots-np.sqrt(mse0[idx].mean(axis=1));bci.append([m,MODELS[ref],'Pooled' if g is None else GF[g],'Both' if k is None else TEMPS[k],np.sqrt(mse.mean())-np.sqrt(mse0.mean()),*np.quantile(b,[.025,.975])])
 frames={'Metrics':pd.DataFrame(rows,columns=['Model','Growth factor','Temperature']+names+['RMSE_CI_low','RMSE_CI_high','Bias_CI_low','Bias_CI_high']), 'Paired bootstrap':pd.DataFrame(bci,columns=['Model','Reference','Growth factor','Temperature','Delta_RMSE','CI_low','CI_high']), 'Donor errors':pd.DataFrame(errors,columns=['Model','Growth factor','Temperature','Donor','RMSE_log','MAE_log','Bias','SSE','SSE_share']), 'Fold audit':pd.DataFrame(folds), 'Curve parameters':pd.DataFrame(parameters,columns=['Held out','Model','Growth factor','Temperature','g0','g1','r','d','Training_RMSE_log','Optimality','nfev']), 'Inner tuning':pd.DataFrame(tuning,columns=['Held out','Model','lambda','l1_ratio','Inner_MSE']), 'Leakage test':pd.DataFrame(check,columns=['Held out','Max prediction change','Status'])}
 obs=[]
 for i,g,k,j in itertools.product(range(11),range(3),range(2),range(10)):
  obs.append([i+1,GF[g],TEMPS[k],MONTHS[j],Y[i,g,k,j],*pred[i,:,g,k,j]])
 frames['OOF predictions']=pd.DataFrame(obs,columns=['Donor','Growth factor','Temperature','Month','Observed_log']+MODELS)
 # Independently reconstruct mean & PLT-only using a full design matrix, not centered shortcut.
 max_diff=0.; max_gf_diff=0.; max_combined_diff=0.
 for i,g,k in itertools.product(range(11),range(3),range(2)):
  tr=np.arange(11)!=i; mtx=np.column_stack((np.tile(np.eye(10),(10,1)),np.repeat(X[tr,0],10))); beta=np.linalg.lstsq(mtx,Y[tr,g,k].ravel(),rcond=None)[0]; pred2=np.column_stack((np.eye(10),np.full(10,X[i,0])))@beta;max_diff=max(max_diff,float(np.max(abs(pred2-pred[i,1,g,k]))))
  for m,features,test in [(2,G0[tr,g,None],G0[i,g,None]),(3,np.column_stack((X[tr,0],G0[tr,g])),np.array([X[i,0],G0[i,g]]))]:
   design=np.column_stack((np.tile(np.eye(10),(10,1)),np.repeat(features,10,axis=0)));co=np.linalg.lstsq(design,Y[tr,g,k].ravel(),rcond=None)[0]; other=np.column_stack((np.eye(10),np.tile(test,(10,1))))@co; dd=float(np.max(abs(other-pred[i,m,g,k])));
   if m==2: max_gf_diff=max(max_gf_diff,dd)
   else: max_combined_diff=max(max_combined_diff,dd)
 assert max(max_diff,max_gf_diff,max_combined_diff)<1e-10
 f=frames['Fold audit']; y=f.Observed_PC1_standardized; pp=f.BPP_pred_standardized; # common training-fold null standardized PC1=0; fold-referenced predictive R²
 q2=1-np.sum((y-pp)**2)/np.sum(y**2)
 # Fit descriptive final candidate using all 11, AFTER OOF. Not part of validation.
 best,errs=tune(X,Y); a,b,z,tr=preproc(X,Y,X); m=reg(GRID[best],11).fit(a,z);ys,p,sign,sd,xs=tr
 final={'candidate':GRID[best], 'inner_MSE':float(errs[best]),'PCA_explained_variance':float(p.explained_variance_ratio_[0]),'PC1_loadings':list(p.components_[0]*sign), 'BPP_intercept_raw_PC1':float(sd*(m.intercept_-np.sum(m.coef_*xs.mean_/xs.scale_))), 'BPP_coef_raw_PC1':list(sd*m.coef_/xs.scale_)}
 # Final refits are descriptive deployment candidates, not validation estimates.
 final_params=[]
 for g,k in itertools.product(range(3),range(2)):
  for name,sc in [('Nested GFP',m.predict(a)*sd),('Direct PLT curve',X[:,0])]:
   co,r,d,rmse,opt,nfev=curve_fit(sc,Y[:,g,k,:]); final_params.append([name,GF[g],TEMPS[k],co[0],co[1],r,d,rmse,opt,nfev])
 frames['Final curve refit']=pd.DataFrame(final_params,columns=['Model','Growth factor','Temperature','g0','g1','r','d','Training_RMSE_log','Optimality','nfev'])
 frames['Baseline verified']=B.reset_index(); frames['Input concentrations']=L;frames['Baseline correlation']=pd.DataFrame(X,columns=['lnPLT0','MPV0','PDW0','PLCR0']).corr().reset_index(names='Parameter')
 for s,d in frames.items():d.to_csv(P/(s.replace(' ','_')+'.csv'),index=False)
 summary={'n_donors':11,'n_OOF':660,'nested_BPP_fold_reference_Q2':float(q2),'nested_BPP_RMSE_std':float(np.sqrt(np.mean((y-pp)**2))), 'PLT_independent_design_maxdiff':max_diff,'GF_independent_design_maxdiff':max_gf_diff,'PLT_GF_independent_design_maxdiff':max_combined_diff,'max_perturbation_change':float(max(z[1] for z in check)),'final_full_data_BPP':final,'versions':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'bootstrap_seed':20261126}
 (P/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)); print(json.dumps(summary,indent=2,ensure_ascii=False));print(frames['Metrics'][frames['Metrics']['Growth factor']=='Pooled'].to_string(index=False));print(frames['Metrics'][frames['Metrics'].Model.isin(['PLT-only','GF-only','Nested GFP'])].to_string(index=False))
if __name__=='__main__': main()
