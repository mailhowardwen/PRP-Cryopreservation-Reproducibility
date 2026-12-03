"""Convert only the specified published workbook to local, generated intermediate tables."""
from pathlib import Path
import pandas as pd
from prp_xread import read
SHEETS = ['S10 P-LCR -20', 'S11 P-LCR -80', 'S12 Platelet contrasts', 'S13 Omnibus', 'S14C Paired flag tests', 'S14E Comparison', 'S14F Flag association', 'S14G Flag records', 'S15 GF -20', 'S16 GF -80', 'S17 GF contrasts', 'S18 GF sensitivity contrasts', 'S19 ICC', 'S1B Controls', 'S2 Baseline', 'S20 Spearman', 'S21 PCA loadings', 'S21 PCA variance', 'S23 Fold audit', 'S24 OOF predictions', 'S25 Inner tuning', 'S27 GFP parameters', 'S28 Fold curve parameters', 'S29 Curve profile', 'S3 PRP characterization', 'S30 Model metrics', 'S31 Paired bootstrap', 'S32 Donor errors', 'S33 Prediction sensitivity', 'S4 PLT -20', 'S5 PLT -80', 'S6 MPV -20', 'S7 MPV -80', 'S8 PDW -20', 'S9 PDW -80']
MONTHS = [1,2,3,4,5,6,7,8,9,12]
def prepare(workbook, p):
    w=read(workbook, set(SHEETS))
    missing=set(SHEETS)-set(w)
    if missing: raise ValueError('Missing published sheets: '+', '.join(sorted(missing)))
    m=p/'PRP_nested_LODO'; r=p/'reference_results'; i=p/'local_inputs'
    r.mkdir(); i.mkdir()
    def table(name):
        rows=w[name]; headers=rows[0]; n=max(k for k,x in enumerate(headers) if x is not None)+1
        rows=[(x+[None]*n)[:n] for x in rows[1:] if any(v is not None for v in x) and not str(x[0]).startswith('Supplementary Table')]
        return pd.DataFrame(rows,columns=headers[:n])
    for name in SHEETS: table(name).to_csv(r/(name+'.csv'),index=False)
    b=table('S2 Baseline'); b.to_csv(m/'baseline.csv',index=False); b.to_csv(i/'baseline_full.csv',index=False)
    ll=[]
    for t,sh in [(-20,'S15 GF -20'),(-80,'S16 GF -80')]:
        for _,row in table(sh).iterrows():
            for mo in MONTHS: ll.append([row.Donor,row.GF,t,mo,row[f'M{mo}']])
    df=pd.DataFrame(ll,columns=['Donor','GF','Temp','Month','Concentration']); assert len(df)==660 and not df.duplicated(['Donor','GF','Temp','Month']).any(); df.to_csv(m/'longitudinal.csv',index=False)
    flags=table('S14G Flag records'); flags.to_csv(i/'flag_raw.csv',index=False); table('S3 PRP characterization').to_csv(i/'subjects.csv',index=False)
    lookup={(int(row.Donor),str(row.Condition),int(row.Month)):row['Recorded flag'] for _,row in flags.iterrows()}; rows=[]
    for k,out in enumerate(['PLT','MPV','PDW','P-LCR']):
        for j,t in enumerate([-20,-80]):
            a=table(f'S{4+2*k+j} {out} {t}')
            for _,row in a.iterrows():
                d=int(row.Donor)
                if j==0: rows.append([out,d,0,0,row['Fresh PRP'],lookup[d,'Fresh PRP',0]])
                for mo in MONTHS: rows.append([out,d,t,mo,row[f'M{mo}'],lookup[d,str(t),mo]])
    a=pd.DataFrame(rows,columns=['Outcome','Donor','Temp','Month','Value','Flag']); assert len(a)==924; a.to_csv(i/'platelet_long.csv',index=False)
    print(f'Prepared {len(b)} donors, {len(df)} growth factor measurements and {len(a)} platelet observations from published tables.')
