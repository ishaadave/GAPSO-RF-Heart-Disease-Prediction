"""Instrumented re-run of the supplied paper-style fixed-subset protocol.

It intentionally uses the source snapshot's global min-max scaling and RF factory so
results are comparable to run_replication.py. It only adds durable per-split logging.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source_snapshot'))
import data_loader as dl
import evaluate as ev
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,roc_auc_score
OUT=ROOT/'fresh_results'; OUT.mkdir(exist_ok=True)

def evaluate(name,X,y,subset):
 rows=[]; Xv=X if subset=='all_features' else X[subset]
 # Matches source evaluate_10fold_cv: shuffled stratified folds, seed 42, RF seed 42+fold.
 skf=StratifiedKFold(n_splits=10,shuffle=True,random_state=42)
 for fold,(tr,te) in enumerate(skf.split(Xv,y),1):
  m=ev.get_rf_model(random_state=41+fold);m.fit(Xv.iloc[tr],y.iloc[tr]);p=m.predict_proba(Xv.iloc[te])[:,1];z=m.predict(Xv.iloc[te])
  rows.append(dict(dataset=name,validation='10-fold CV',split_id=fold,feature_setting='all_features' if subset=='all_features' else 'fixed_paper_subset',seed=42,train_rows=len(tr),test_rows=len(te),positive_class=1,accuracy_percent=100*accuracy_score(y.iloc[te],z),precision_percent=100*precision_score(y.iloc[te],z,zero_division=0),recall_percent=100*recall_score(y.iloc[te],z,zero_division=0),roc_auc_percent=100*roc_auc_score(y.iloc[te],p),selected_features=';'.join(Xv.columns)))
 # Matches source evaluate_holdout exactly: test sizes 91/81 and seeds 42+i*7.
 test_size=91 if name=='Cleveland' else 81
 for run,seed in enumerate([42,49,56,63,70],1):
  xt,xq,yt,yq=train_test_split(Xv,y,test_size=test_size,random_state=seed,stratify=y)
  m=ev.get_rf_model(random_state=seed);m.fit(xt,yt);p=m.predict_proba(xq)[:,1];z=m.predict(xq)
  rows.append(dict(dataset=name,validation='70/30 holdout',split_id=run,feature_setting='all_features' if subset=='all_features' else 'fixed_paper_subset',seed=seed,train_rows=len(xt),test_rows=len(xq),positive_class=1,accuracy_percent=100*accuracy_score(yq,z),precision_percent=100*precision_score(yq,z,zero_division=0),recall_percent=100*recall_score(yq,z,zero_division=0),roc_auc_percent=100*roc_auc_score(yq,p),selected_features=';'.join(Xv.columns)))
 return rows

dc,ds=dl.load_cleveland(ROOT/'data'/'cleveland_raw.csv'),dl.load_statlog(dat_path=ROOT/'data'/'heart.dat')
xc,yc=dl.get_preprocessed_data(dc);xs,ys=dl.get_preprocessed_data(ds)
rows=[]
for name,X,y,sub in [('Cleveland',xc,yc,dl.CLEVELAND_SELECTED),('Statlog',xs,ys,dl.STATLOG_SELECTED)]:
 rows+=evaluate(name,X,y,'all_features');rows+=evaluate(name,X,y,sub)
d=pd.DataFrame(rows);d.to_csv(OUT/'fresh_per_split_metrics.csv',index=False)
summary=d.groupby(['dataset','validation','feature_setting'],as_index=False)[['accuracy_percent','precision_percent','recall_percent','roc_auc_percent']].mean()
summary.to_csv(OUT/'fresh_summary_metrics.csv',index=False)
meta={'command':'python fresh_paper_logger.py','source':'source_snapshot/evaluate.py and data_loader.py','preprocessing':'MinMaxScaler is fit before split in source data_loader.get_preprocessed_data','rf':{'n_estimators':1000,'max_depth':10,'min_samples_split':4,'min_samples_leaf':2,'criterion':'gini'},'cv':'StratifiedKFold(n_splits=10, shuffle=True, random_state=42)','holdout':'stratified test_size=91 Cleveland / 81 Statlog; seeds 42,49,56,63,70; arithmetic mean of five results','positive_class':'1; Cleveland supplied target is 0/1, Statlog source maps 1->0 and 2->1'}
(OUT/'fresh_run_metadata.json').write_text(json.dumps(meta,indent=2))
print(summary.to_string(index=False))
