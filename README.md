# Multimodal language-network efficiency and aphasia severity (ARC, N = 135)

Analysis code for the comparison of language-network efficiency derived from four
connectivity modalities — diffusion streamline count (**SL-count**), fractional
anisotropy (**FA**), resting-state fMRI (**rs-fMRI**) and the Lesion Quantification
Toolkit (**LQT**) — as predictors of post-stroke language impairment (WAB-AQ) in the
Aphasia Recovery Cohort.

## Pipeline

Connectivity matrices (AAL, 116 regions) → per-edge min–max scaling across subjects →
Floyd–Warshall efficiency over the language-network nodes (language efficiency) or
all 116 nodes (global efficiency) → statistics against WAB-AQ.

## Quick start

```bash
pip install -r requirements.txt
# put the input files in data/ 
./run_all.sh           
```

Paths can be overridden: `ARC_DATA=/path/to/data ARC_OUT=/path/to/out ./run_all.sh`.
`run_final135_regressions.py` must run first: it computes the efficiency values and
caches them in `results/_efficiency_cache_N135.csv`, which the later scripts read.

## Scripts → reported results

| Result in manuscript | Script (`src/`) | Output file(s) in `results/` |
|---|---|---|
| Demographics (N = 135) | `run_final135_regressions.py` | `final_demographics_*` |
| Fig. 3 – cross-modality correlations of language-network efficiency | `run_final135_heatmaps.py` | `language_efficiency_correlation_heatmap.png`, `efficiency_correlation_*`, `rsa_*`, `efficiency_wabaq_*` |
| Table 2 – bivariate efficiency → WAB-AQ regressions (global & language) | `run_final135_beta_tables.py` | `analysis2_beta_table.csv/.xlsx` |
| Table 3 – LQT vs other modalities (Williams' t, Zou CI, bootstrap, Vuong) | `run_final135_lqt_superiority.py` | `analysis5_lqt_superiority*.csv/.xlsx` |
| Fig. 4 – language efficiency vs WAB-AQ scatter plots | `run_final135_fig_language_only.py` | `analysis2_language_only_regression.png/.pdf` |
| Table 4 – combined global + language efficiency model | `run_final135_combined_eff.py` | `analysis2c_combined_efficiency.csv/.xlsx` |
| Table 5 – hierarchical regression over lesion controls | `run_final135_beta_tables.py` (from `run_final135_regressions.py` models) | `analysis3_beta_table.csv/.xlsx`, `analysis3_hierarchical.*` |
| Table 6 – covariate-adjusted models (age, post-stroke interval, fROI lesion) | `run_final135_regressions.py` | `analysis4_covariate_models.csv/.xlsx`, `analysis4_full_model_summaries.txt`, `analysis4_covariate_regression.png` |
| Supplementary – N = 140 vs N = 135 / 5 excluded vs retained | `run_final135_compare_140vs135.py` | `compare_140vs135_*` |

`src/posthoc_common.py` holds the shared data loader (`load_all`) and efficiency utilities.



