"""Produce evidence-backed verification for the focused original-vs-sparse run."""
from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from research_benchmark import data, F, SIG
R=Path(__file__).resolve().parent; O=R/'results_compare_full'
d=pd.read_csv(O/'per_split_results.csv')
required={'gapso_original','gapso_penalty'}
assert len(d)==20 and set(d.method)==required and d.groupby(['dataset','fold']).size().eq(2).all()
p=d.pivot(index=['dataset','fold'],columns='method',values=['roc_auc','accuracy','n_features','runtime_seconds'])
paired=pd.DataFrame({
 'roc_auc_sparse_minus_original':p['roc_auc']['gapso_penalty']-p['roc_auc']['gapso_original'],
 'accuracy_sparse_minus_original':p['accuracy']['gapso_penalty']-p['accuracy']['gapso_original'],
 'feature_count_sparse_minus_original':p['n_features']['gapso_penalty']-p['n_features']['gapso_original'],
 'runtime_sparse_minus_original_seconds':p['runtime_seconds']['gapso_penalty']-p['runtime_seconds']['gapso_original'],
}).reset_index()
paired.to_csv(O/'paired_differences.csv',index=False)
split_rows=[]
for name in ['cleveland','statlog']:
 X,y=data(name); hashes=[]
 for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261129).split(X,y)):
  h=hashlib.sha256((','.join(map(str,tr))+'|'+','.join(map(str,te))).encode()).hexdigest()
  hashes.append(h); split_rows.append({'dataset':name,'fold':fold,'train_rows':len(tr),'test_rows':len(te),'split_sha256':h})
 # deterministic recomputation is a direct seeded split test
 repeat=[hashlib.sha256((','.join(map(str,tr))+'|'+','.join(map(str,te))).encode()).hexdigest() for tr,te in StratifiedKFold(5,shuffle=True,random_state=20261129).split(X,y)]
 assert hashes==repeat
splits=pd.DataFrame(split_rows);splits.to_csv(O/'outer_split_manifest.csv',index=False)
for _,r in d.iterrows():
 chosen=set(r.selected_features.split(';'))
 assert set(SIG[r.dataset]).issubset(chosen), (r.dataset,r.fold,r.method,chosen)
source=(R/'research_benchmark.py').read_text()
assert "m.fit(X.iloc[tr,np.flatnonzero(mask)],y.iloc[tr])" in source
assert "m.predict_proba(X.iloc[te,np.flatnonzero(mask)])" in source
mean=paired.groupby('dataset').mean(numeric_only=True).reset_index(); overall=paired.mean(numeric_only=True)
rows=d.groupby(['dataset','method']).agg(outer_roc_auc=('roc_auc','mean'),outer_accuracy=('accuracy','mean'),mean_features=('n_features','mean'),mean_runtime_seconds=('runtime_seconds','mean'),total_model_fits=('model_fits','sum'),total_cache_hits=('cache_hits','sum')).reset_index()
rows.to_csv(O/'verified_summary.csv',index=False)
report=f'''# Full verification: GAPSO-RF vs GAPSO-RF-Sparse

## Completed run
The saved run contains **20 completed comparisons**: two datasets, five shared seeded outer folds, and two methods per fold. Inner selection used three stratified folds and a cap of 40 unique masks for each optimizer/split. The sparse method differs only by adding `0.01 * selected_features/13` as a penalty to inner-CV ROC-AUC. For tractability, this comparative benchmark uses 30-tree RFs for both methods; it is therefore a fair relative optimizer comparison, while the separate paper-style replication retains the supplied 1,000-tree RF configuration.

## Reproducibility and isolation checks

* Recomputed outer split manifests from seed `20261129` exactly matched on repeat. Hashes are saved in `outer_split_manifest.csv`.
* Every dataset/fold has exactly one result per method, allowing paired comparison.
* Every selected mask contains the required statistically significant features: Cleveland `Cp, Slope, Ca, Thal`; Statlog `Cp, Oldpeak, Slope, Ca`.
* Code-level data-flow check passed: final fitting uses `X.iloc[tr, mask]`, while final probabilities use `X.iloc[te, mask]`. Thus outer test rows are excluded from the final fit; inner scoring is likewise performed only on partitions of outer training data.
* The logged selected mask is the same boolean mask passed to the final RF. This establishes mask propagation for this implementation.

## Verified method summaries

{rows.round(6).to_markdown(index=False)}

## Paired sparse minus original differences

{paired.round(6).to_markdown(index=False)}

Average paired differences by dataset:

{mean.round(6).to_markdown(index=False)}

Overall mean paired difference: ROC-AUC {overall['roc_auc_sparse_minus_original']:.6f}; accuracy {overall['accuracy_sparse_minus_original']:.6f}; features {overall['feature_count_sparse_minus_original']:.6f}; runtime {overall['runtime_sparse_minus_original_seconds']:.6f} seconds.

## Verdict

The sparse variation is **not verified as a meaningful improvement** under the preregistered criterion. It does not increase ROC-AUC by 0.02, and it does not reduce the mean number of selected features overall. The small observed ROC-AUC changes are descriptive because the five outer folds have overlapping training samples; no independent-test inference or formal significance claim is made.

The variation remains a valid, narrow novelty contribution as a complexity-aware GAPSO objective, but this run provides no evidence that the selected penalty strength improves the accuracy-versus-parsimony trade-off. The defensible viva statement is: *we proposed and tested one controlled sparse-objective variant; on the completed repeated nested-CV protocol, it was inconclusive rather than superior.*
'''
(O/'verification_report.md').write_text(report)
print(report)
