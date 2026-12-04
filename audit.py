from pathlib import Path
import hashlib, pandas as pd
ROOT=Path(__file__).resolve().parent
F=['Age','Sex','Cp','Trestbps','Chol','Fbs','Restecg','Thalach','Exang','Oldpeak','Slope','Ca','Thal']
def read(n):
 p=ROOT/'data'/('cleveland_raw.csv' if n=='cleveland' else 'heart.dat')
 d=pd.read_csv(p) if n=='cleveland' else pd.read_csv(p,sep=r'\s+',header=None)
 d.columns=F+['target']; return d
rows=[]; ds={}
for n in ['cleveland','statlog']:
 d=read(n); ds[n]=d; file=ROOT/'data'/('cleveland_raw.csv' if n=='cleveland' else 'heart.dat')
 rows.append(dict(dataset=n,rows=len(d),columns=len(d.columns),targets=str(d.target.value_counts().sort_index().to_dict()),missing_markers=int((d.astype(str)=='?').sum().sum()),duplicate_rows=int(d.duplicated().sum()),feature_names=';'.join(F),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
c=ds['cleveland'].copy(); s=ds['statlog'].copy(); s.target=s.target.map({1:'0',2:'1'}); c.target=c.target.astype(str)
keys=set(c.astype(str).agg('|'.join,axis=1)); overlap=sum(x in keys for x in s.astype(str).agg('|'.join,axis=1))
out=ROOT/'results'; out.mkdir(exist_ok=True)
pd.DataFrame(rows).assign(exact_cross_dataset_overlap=overlap).to_csv(out/'data_audit.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False)); print('Exact cross-dataset rows:',overlap)
