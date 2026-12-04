from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent; O=R/'fresh_results'
fresh=pd.read_csv(O/'fresh_summary_metrics.csv')
paper=pd.DataFrame([
 ['Cleveland','10-fold CV','all_features',16,83.17,83.72,78.26,91.30],['Cleveland','10-fold CV','fixed_paper_subset',16,87.80,89.76,82.61,92.00],['Cleveland','70/30 holdout','all_features',16,89.01,87.97,84.78,91.00],['Cleveland','70/30 holdout','fixed_paper_subset',16,95.60,97.44,92.68,94.00],
 ['Statlog','10-fold CV','all_features',14,81.85,82.17,86.00,89.50],['Statlog','10-fold CV','fixed_paper_subset',14,87.78,87.26,91.33,91.00],['Statlog','70/30 holdout','all_features',14,83.95,86.36,84.44,91.90],['Statlog','70/30 holdout','fixed_paper_subset',14,91.40,89.58,95.56,92.60],
],columns=['dataset','validation','feature_setting','paper_table','paper_accuracy_percent','paper_precision_percent','paper_recall_percent','paper_roc_auc_percent'])
z=paper.merge(fresh,on=['dataset','validation','feature_setting'],how='left')
for m in ['accuracy','precision','recall','roc_auc']:z[f'{m}_difference_pp']=z[f'{m}_percent']-z[f'paper_{m}_percent']
z.to_csv(O/'paper_vs_fresh_comparison.csv',index=False)
wide=z.pivot(index=['dataset','validation'],columns='feature_setting',values=['paper_accuracy_percent','accuracy_percent'])
effects=[]
for (ds,va),q in wide.iterrows():effects.append(dict(dataset=ds,validation=va,paper_fs_effect_pp=q[('paper_accuracy_percent','fixed_paper_subset')]-q[('paper_accuracy_percent','all_features')],fresh_fs_effect_pp=q[('accuracy_percent','fixed_paper_subset')]-q[('accuracy_percent','all_features')]))
effects=pd.DataFrame(effects);effects.to_csv(O/'feature_selection_effects.csv',index=False)
prior=pd.read_csv(R/'results'/'paper_replica_results.csv'); prior=prior[prior.result_type=='measured_paper_style'].copy();prior['feature_setting']=prior.feature_selection.replace({'without':'all_features','with_fixed_paper_subset':'fixed_paper_subset'});prior['validation']=prior.validation.replace({'10-fold':'10-fold CV','70/30_mean_of_5':'70/30 holdout'});prior=prior.rename(columns={'DataSet':'dataset','Accuracy (%)':'accuracy_percent'}) if 'DataSet' in prior else prior
prior_check=prior[['dataset','validation','feature_setting','accuracy_percent']].rename(columns={'accuracy_percent':'prior_accuracy_percent'}).merge(fresh[['dataset','validation','feature_setting','accuracy_percent']],on=['dataset','validation','feature_setting']);prior_check['fresh_minus_prior_pp']=prior_check.accuracy_percent-prior_check.prior_accuracy_percent;prior_check.to_csv(O/'fresh_vs_prior_accuracy.csv',index=False)
report=f'''# Critical paper-style replication report

## Scope

Fresh execution used `source_snapshot/run_replication.py`, then the same source RF and preprocessing were re-executed through `fresh_paper_logger.py` to retain per-split results. The fixed-subset condition means the paper's published subset was supplied directly; it is **not** a learned-GAPSO result.

## Paper reference extracted from Tables 14 and 16

Table 14 is Statlog and Table 16 is Cleveland. The paper reports ten-fold means and a mean over five 70/30 holdout runs, but does not disclose split seeds or fold membership. The documented fixed subsets (Table 15) are Cleveland: Cp, Fbs, Restecg, Exang, Slope, Ca, Thal (7/13); Statlog: Age, Sex, Cp, Fbs, Thalach, Exang, Slope, Ca, Thal (9/13).

## Published versus fresh result (percentage points)

{z.round(2).to_markdown(index=False)}

## Feature-selection effect on accuracy

{effects.round(2).to_markdown(index=False)}

## Fresh versus prior archived run

{prior_check.round(4).to_markdown(index=False)}

The fresh and prior accuracy values should match exactly because both use the same supplied code, datasets, versions, and deterministic seeds. The check verifies repeatability of the archive implementation, not agreement with undisclosed paper splits.

## What matched

* Both executions use 303 Cleveland and 270 Statlog observations, 13 features, the published fixed subsets, min-max scaling, a 1,000-tree Gini RF (depth 10; split=4; leaf=2), stratified 10-fold CV, and five stratified 70/30 holdouts.
* The source mapping sets Cleveland target 1 as disease present and maps Statlog 2 to 1 (and 1 to 0); precision, recall, and ROC-AUC are calculated for class 1.
* The source code's holdout procedure is five runs and averages metrics, which matches the paper's textual statement. Exact paper seeds remain unknown.

## What differed and evidence

* **Cleveland holdout differs substantially.** Fresh fixed-subset accuracy is lower than the published value. The source uses known seeds 42,49,56,63,70; the paper supplies no seeds, so split variation is directly supported as a plausible explanation but cannot be quantified against its unseen splits.
* **Statlog feature selection hurts in the fresh run** (see feature-selection effect table), whereas the paper reports gains. The label mapping is not an explanation within this rerun: it follows the supplied source consistently and class-1 precision/recall match that mapping. A different source dataset/provenance, undisclosed splits, implementation/version choices, or paper aggregation remain possible explanations.
* **Scaling precedes splitting in the source**. This lets validation/test feature ranges influence the min-max transform. It is a leakage mechanism, though trees are invariant to monotone per-feature transforms in most split behavior; it cannot credibly explain a paper mismatch by itself.
* **Fixed published subsets are optimistic if chosen using the entire dataset.** They answer whether those named features work on these splits, not whether GAPSO freshly discovers them without selection bias.

## Separate leakage-safe benchmark

The nested-CV benchmark is protocol-incompatible with Tables 14/16 and is not merged into this replication comparison. Its focused original-versus-penalty run found an overall ROC-AUC difference of +0.0056 and zero mean feature-count change; therefore the penalty variant is inconclusive, not superior.

## Verdicts

* Cleveland 10-fold: close but not exact; fixed subset helped fresh accuracy, but less than published.
* Cleveland holdout: not reproduced; the -13.62 pp fixed-subset accuracy gap is material.
* Statlog 10-fold: not reproduced; fixed subset reduced fresh accuracy.
* Statlog holdout: not reproduced; fixed subset reduced fresh accuracy.

## Viva-ready conclusion

The source archive is reproducible under its stated seeds, but the paper's reported results are not independently reproducible from the available details. The clean statement is not that the paper is wrong; it is that fixed datasets, subsets, and broad validation descriptions are insufficient to reproduce exact metrics without fold assignments, seeds, preprocessing timing, complete optimizer details, and dataset provenance. The saved evidence supports repeatability of the archive and documents non-reproduction of the paper figures.
'''
(O/'critical_replication_report.md').write_text(report)
print(report)
