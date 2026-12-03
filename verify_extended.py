"""Donor exclusion sensitivity refits. Resampling is handled by lock_resampling.py."""
from pathlib import Path
import sys,itertools,json
import numpy as np,pandas as pd
from scipy.stats import rankdata, f, chi2
from scipy.optimize import minimize_scalar
from statsmodels.stats.multitest import multipletests
P=Path(__file__).resolve().parent; M=P/'PRP_nested_LODO'; R=P/'reference_results'; O=P/'audit_outputs'; O.mkdir(exist_ok=True)
sys.path.insert(0,str(M)); import run_nested_lodo as n
read=lambda s:pd.read_csv(R/(s+'.csv'))
# fixed scoring and full reduced-cohort nested LODO refits (10 outer donors, 9 training)
oof=pd.read_csv(M/'OOF_predictions.csv'); rr=[]
def evaluate(label,df):
 for gf,temp in [('Pooled','Both')]+list(itertools.product(n.GF,n.TEMPS)):
  d=df if gf=='Pooled' else df[(df['Growth factor']==gf)&(df.Temperature==temp)]
  for model in n.MODELS:
   met=n.metrics(d.Observed_log,d[model]);rr.append([label,gf,temp,model,met[0],met[1],met[2],met[3]])
evaluate('All',oof);evaluate('Exclude flagged observation (fixed OOF)',oof[~((oof.Donor==2)&(oof['Growth factor']=='TGF-β1')&(oof.Temperature==-20)&(oof.Month==12))])
for donor in [2,11]:
 evaluate(f'Exclude donor {donor} (fixed OOF)',oof[oof.Donor!=donor]); records=[];ids=np.where(n.DONORS!=donor)[0]
 for i in ids:
  tr=ids[ids!=i];pred,*_=n.outer(n.X[tr],n.Y[tr],n.G0[tr],n.X[[i]],n.G0[[i]])
  for g,k,j in itertools.product(range(3),range(2),range(10)):
   records.append([i+1,n.GF[g],n.TEMPS[k],n.MONTHS[j],n.Y[i,g,k,j],*pred[:,g,k,j]])
 evaluate(f'Exclude donor {donor} (full refit)',pd.DataFrame(records,columns=oof.columns))
a=pd.DataFrame(rr,columns=['Scenario','GF','Temp','Model','n','R2','RMSE','MAE']);a.to_csv(O/'prediction_sensitivity_rerun.csv',index=False);ref=read('S33 Prediction sensitivity');a.Temp=a.Temp.astype(str);ref.Temp=ref.Temp.astype(str);k=['Scenario','GF','Temp','Model'];a=ref.merge(a,on=k,suffixes=('_ref','_rerun'));print('Sensitivity rows',len(a),'max RMSE difference',max(abs(a.RMSE_ref-a.RMSE_rerun)))
