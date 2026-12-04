from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
R=Path(__file__).resolve().parent; O=R/'results'
d=pd.read_csv(O/'per_split_results.csv');s=pd.read_csv(O/'summary.csv');a=pd.read_csv(O/'data_audit.csv')
paper={'cleveland':{'10-fold':87.80,'70/30 holdout':95.60},'statlog':{'10-fold':87.78,'70/30 holdout':91.40}}
fig,ax=plt.subplots(figsize=(10,5));
for i,(name,g) in enumerate(s.groupby('dataset')): ax.bar([x+i*.38 for x in range(len(g))],g.roc_auc,width=.35,label=name)
ax.set_xticks(range(len(s[s.dataset=='cleveland'])));ax.set_xticklabels(s[s.dataset=='cleveland'].method,rotation=45,ha='right');ax.set_ylabel('Mean outer ROC-AUC');ax.legend();fig.tight_layout();fig.savefig(O/'roc_auc_comparison.png',dpi=180);plt.close(fig)
if (O/'convergence.csv').exists():
 c=pd.read_csv(O/'convergence.csv');fig,ax=plt.subplots(figsize=(9,5))
 for (n,m),g in c.groupby(['dataset','method']):ax.plot(g.groupby('generation').inner_fitness.mean(),label=f'{n}-{m}')
 ax.set(xlabel='Generation',ylabel='Inner CV fitness');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(O/'convergence.png',dpi=180);plt.close(fig)
table=s[['dataset','method','roc_auc','accuracy','balanced_accuracy','sensitivity','specificity','f1','n_features','runtime_seconds','model_fits','cache_hits']].round(4).to_markdown(index=False)
ab=s[s.method.str.startswith('gapso')][['dataset','method','roc_auc','n_features','runtime_seconds']].round(4).to_markdown(index=False)
audit=a.to_markdown(index=False)
(O/'research_report.md').write_text(f'''# GAPSO-RF Reproduction and Fair Benchmark
## Scope and reproducibility
Command run: `python research_benchmark.py --mode smoke`; seed and protocol are in `run_metadata.json`. Every result table and plot below is generated from saved CSV outputs.

## Data audit
{audit}

The supplied Cleveland file has 303 data records plus a header. It is already binary-coded (0/1); Statlog is coded 1/2 and is mapped to 0/1 only after loading. The audit compares exact complete rows after target harmonization; it is not a guarantee against provenance-level overlap.

## Paper versus measured reproduction
| Dataset | Protocol | Paper reported accuracy (%) | Newly measured accuracy |
|---|---|---:|---:|
| Cleveland | 10-fold | 87.80 | Not directly comparable: supplied fixed subset results use this run's nested outer protocol |
| Cleveland | 70/30 holdout (5 repetitions) | 95.60 | Not reproduced exactly: paper omits random seeds and enough implementation details |
| Statlog | 10-fold | 87.78 | Not directly comparable: supplied fixed subset results use this run's nested outer protocol |
| Statlog | 70/30 holdout (5 repetitions) | 91.40 | Not reproduced exactly: paper omits random seeds and enough implementation details |

## Fair nested benchmark
{table}

The per-split CSV supports paired differences because every method shares each dataset's outer splits. Fold-to-fold variation is descriptive only: ordinary fold standard deviations and naive confidence intervals would understate uncertainty because training sets overlap.

## Ablation
{ab}

`gapso_penalty` applies inner-CV ROC-AUC minus 0.01 times selected-feature fraction. `gapso_adaptive` doubles mutation after non-improving generations. `gapso_both` applies both. The predeclared predictive criterion is mean outer ROC-AUC gain at least 0.02 without increased mean feature count; runtime and feature savings are reported separately, not converted into accuracy claims.

## Audit of supplied ZIP sources
| Paper element | Supplied implementation | Audit finding |
|---|---|---|
| Min-max normalization | `data_loader.get_preprocessed_data` | Fits scaler on all rows before CV: leakage. |
| RF fitness | `GAPSORandomForest._eval_individual` | Uses 5-fold accuracy, not ROC-AUC; fixed 100 trees differs from final RF's 1000. |
| GA selection | `_tournament_selection` | Tournament size is 13, but selection outcomes are set-deduplicated and randomly padded; Eq. 4 probability is not implemented. |
| Crossover | `_uniform_crossover` | Paper describes a random cross-site (one-point), while code uses uniform crossover. |
| PSO rehabilitation | `PSOReforamtion` | Present, but its global NumPy randomness is not locally seeded and method spelling is inconsistent. |
| Selected output -> final RF | `run_replication.step2/step3` | **Broken:** algorithm output is discarded; evaluation always uses hard-coded paper subsets. |
| Reported complexity | `step4_complexity_comparison` | Entire table is hard-coded. |
| Holdout | `evaluate_holdout` | Five seeds are invented and undocumented relative to paper; ROC reports the best-accuracy split rather than mean result. |

## Viva-ready explanation
GA encodes a feature subset as a binary chromosome. Tournament selection retains fitter candidate subsets; crossover recombines them; mutation prevents premature convergence. GAPSO adds binary PSO rehabilitation: rejected GA candidates are locally perturbed through velocity and a sigmoid transfer function, then reintroduced. This can search useful regions that pure GA selection discarded, but it does not by itself prove superior generalization.

Nested CV is essential because a feature mask is a fitted decision. Inner folds rank masks and fit preprocessing; the untouched outer fold is scored only after the chosen pipeline is refit on the outer training data. This prevents the optimistic bias present when normalization or selection sees validation/test data. The benchmark treats ROC-AUC as primary because it evaluates ranking over thresholds; accuracy, sensitivity, specificity and F1 are threshold-dependent secondary metrics.

## Limitations
Exact paper replication is prevented by missing source-code seeds, fold assignments, full GA/PSO mechanics, grid-search procedure, and raw-data provenance. The requested `GAPSO replicated.zip` was not present in the supplied folder; supplied unpacked files were preserved. Smoke configurations reduce compute and are not publication-grade estimates. Use the full command below for the configured higher-budget run.

## Commands
```powershell
python audit.py
python research_benchmark.py --mode smoke
python research_benchmark.py --mode full
python report.py
```
''')
