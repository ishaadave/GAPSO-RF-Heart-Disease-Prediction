"""Seeded, nested-CV benchmark for paper-style and improved GAPSO-RF."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,accuracy_score,balanced_accuracy_score,recall_score,f1_score
R=Path(__file__).resolve().parent
F=['Age','Sex','Cp','Trestbps','Chol','Fbs','Restecg','Thalach','Exang','Oldpeak','Slope','Ca','Thal']
FIX={'cleveland':['Cp','Fbs','Restecg','Exang','Slope','Ca','Thal'],'statlog':['Age','Sex','Cp','Fbs','Thalach','Exang','Slope','Ca','Thal']}
SIG={'cleveland':['Cp','Slope','Ca','Thal'],'statlog':['Cp','Oldpeak','Slope','Ca']}
def data(n):
 d=pd.read_csv(R/'data'/('cleveland_raw.csv' if n=='cleveland' else 'heart.dat'),sep=',' if n=='cleveland' else r'\s+',header=0 if n=='cleveland' else None);d.columns=F+['y'];d=d.replace('?',np.nan);d[F]=d[F].apply(pd.to_numeric,errors='coerce');d.y=d.y.map({1:0,2:1}) if n=='statlog' else d.y.astype(int);return d[F],d.y
def model(seed,lr=False):
 m=LogisticRegression(max_iter=2000,random_state=seed) if lr else RandomForestClassifier(n_estimators=30,max_depth=10,min_samples_split=4,min_samples_leaf=2,random_state=seed,n_jobs=-1)
 return Pipeline([('impute',SimpleImputer(strategy='median')),('scale',MinMaxScaler()),('model',m)])
def score(y,p):
 z=(p>=.5).astype(int);return {'roc_auc':roc_auc_score(y,p),'accuracy':accuracy_score(y,z),'balanced_accuracy':balanced_accuracy_score(y,z),'sensitivity':recall_score(y,z),'specificity':recall_score(y,z,pos_label=0),'f1':f1_score(y,z)}
class Search:
 def __init__(s,kind,pen=0,adapt=False,budget=40,pop=12,gens=5):s.kind,s.pen,s.adapt,s.budget,s.pop,s.gens=kind,pen,adapt,budget,pop,gens
 def run(s,X,y,cv,seed,sig):
  rng=np.random.default_rng(seed);cache={};fits=hits=0;n=X.shape[1];si=np.array([F.index(f) for f in sig]);hist=[]
  def ev(a):
   nonlocal fits,hits
   k=tuple(a.astype(int))
   if k in cache:hits+=1;return cache[k]
   if len(cache)>=s.budget or not a.any():return -np.inf
   v=[]
   for tr,va in cv.split(X,y):
    m=model(seed+fits);m.fit(X.iloc[tr,np.flatnonzero(a)],y.iloc[tr]);v.append(roc_auc_score(y.iloc[va],m.predict_proba(X.iloc[va,np.flatnonzero(a)])[:,1]))
   fits+=len(v);cache[k]=float(np.mean(v)-s.pen*a.mean());return cache[k]
  def ini():
   a=rng.integers(0,2,n,dtype=int);a[si]=1;return a
  if s.kind=='random':pop=[ini() for _ in range(s.budget)];[ev(a) for a in pop]
  elif s.kind=='pso':
   pop=[ini() for _ in range(s.pop)];best=[a.copy() for a in pop];vel=rng.uniform(-1,1,(s.pop,n));[ev(a) for a in pop]
   for g in range(s.gens):
    gbest=max(best,key=ev)
    for i,a in enumerate(pop):
     vel[i]=.729*vel[i]+1.494*rng.random(n)*(best[i]-a)+1.494*rng.random(n)*(gbest-a);pop[i]=(rng.random(n)<1/(1+np.exp(-np.clip(vel[i],-4,4)))).astype(int);pop[i][si]=1
     if ev(pop[i])>ev(best[i]):best[i]=pop[i].copy()
    hist.append(ev(max(best,key=ev)))
  else:
   pop=[ini() for _ in range(s.pop)]
   for g in range(s.gens):
    vals=np.array([ev(a) for a in pop]);hist.append(float(vals.max()));elite=[pop[i].copy() for i in vals.argsort()[-s.pop//2:]];rate=.07*(2 if s.adapt and g and hist[-1]<=hist[-2] else 1);child=[]
    while len(child)<s.pop//2:
     a,b=elite[rng.integers(len(elite))],elite[rng.integers(len(elite))];q=np.where(rng.integers(0,2,n),a,b).astype(int);q^=(rng.random(n)<rate);q[si]=1;child.append(q)
    if s.kind=='gapso':
     low=[pop[i] for i in vals.argsort()[:s.pop//2]];gb=max(elite,key=ev);reh=[]
     for a in low:q=(rng.random(n)<1/(1+np.exp(-(rng.uniform(-1,1,n)+1.494*rng.random(n)*(gb-a))))).astype(int);q[si]=1;reh.append(q)
     pop=elite+child[:s.pop//4]+reh[:s.pop//4]
    else:pop=elite+child
  k=max(cache,key=cache.get);return np.array(k,dtype=bool),cache[k],fits,hits,hist
def variants(a):
 q=dict(budget=a.budget,pop=a.pop,gens=a.gens)
 return [('all_lr',None),('all_rf',None),('fixed_paper',None),('random',Search('random',**q)),('ga',Search('ga',**q)),('pso',Search('pso',**q)),('gapso_original',Search('gapso',**q)),('gapso_penalty',Search('gapso',pen=.01,**q)),('gapso_adaptive',Search('gapso',adapt=True,**q)),('gapso_both',Search('gapso',pen=.01,adapt=True,**q))]
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','full'],default='smoke');p.add_argument('--scope',choices=['all','comparison'],default='all');p.add_argument('--out',default='results');p.add_argument('--seed',type=int,default=20261129);a=p.parse_args();a.outer,a.inner,a.budget,a.pop,a.gens=(2,2,8,4,2) if a.mode=='smoke' else (5,3,40,10,5);out=R/a.out;out.mkdir(exist_ok=True);rows=[];fs=[];con=[]
 for name in ['cleveland','statlog']:
  X,y=data(name);outer=StratifiedKFold(a.outer,shuffle=True,random_state=a.seed)
  for fold,(tr,te) in enumerate(outer.split(X,y)):
   active=variants(a) if a.scope=='all' else [x for x in variants(a) if x[0] in ('gapso_original','gapso_penalty')]
   for method,search in active:
    start=time.perf_counter();fits=hits=0;hist=[]
    if method=='all_lr':mask=np.ones(13,bool);m=model(a.seed+fold,True)
    elif method=='all_rf':mask=np.ones(13,bool);m=model(a.seed+fold)
    elif method=='fixed_paper':mask=np.array([f in FIX[name] for f in F]);m=model(a.seed+fold)
    else:mask,fit,fits,hits,hist=search.run(X.iloc[tr].reset_index(drop=True),y.iloc[tr].reset_index(drop=True),StratifiedKFold(a.inner,shuffle=True,random_state=a.seed+fold),a.seed+fold,SIG[name]);m=model(a.seed+fold)
    m.fit(X.iloc[tr,np.flatnonzero(mask)],y.iloc[tr]);r=dict(dataset=name,fold=fold,method=method,**score(y.iloc[te],m.predict_proba(X.iloc[te,np.flatnonzero(mask)])[:,1]),n_features=int(mask.sum()),runtime_seconds=time.perf_counter()-start,model_fits=fits,cache_hits=hits,selected_features=';'.join(np.array(F)[mask]));rows.append(r);fs.extend(dict(dataset=name,fold=fold,method=method,feature=f) for f in np.array(F)[mask]);con.extend(dict(dataset=name,fold=fold,method=method,generation=i,inner_fitness=x) for i,x in enumerate(hist));pd.DataFrame(rows).to_csv(out/'per_split_results.csv',index=False)
 pd.DataFrame(fs).to_csv(out/'feature_selection.csv',index=False);pd.DataFrame(con).to_csv(out/'convergence.csv',index=False);d=pd.DataFrame(rows);summ=d.groupby(['dataset','method']).mean(numeric_only=True).reset_index();summ.to_csv(out/'summary.csv',index=False);(out/'run_metadata.json').write_text(json.dumps({'mode':a.mode,'scope':a.scope,'seed':a.seed,'outer_folds':a.outer,'inner_folds':a.inner,'unique_mask_budget':a.budget,'meaningful_improvement':'Predeclared: mean outer ROC-AUC gain >=0.02 with no higher mean feature count. Feature and time changes are independent outcomes.','leakage_control':'Preprocessing and search fitness are fit only on each inner-training partition; outer test rows are used only once after refit.'},indent=2));print(summ.to_string(index=False))
if __name__=='__main__':main()

