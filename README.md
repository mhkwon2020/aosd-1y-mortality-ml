# Machine learning prediction of 1-year mortality in adult-onset Still's disease

Analysis code for:

> Kwon M, Lee S, Hong JY, Joung CI, Song YS, Kim JY, Jung Y. Machine Learning Prediction of 1-Year Mortality in Adult-Onset Still's Disease Using Nationwide Claims Data: Calibration and Clinical Utility Under Extreme Class Imbalance. *J Korean Med Sci* (submitted).

The study used the National Health Information Database of the Korean National Health Insurance Service (NHIS), linked to the national health screening database and Statistics Korea death records. Models were developed on the NHIS closed analysis server; validation-set predictions were then exported and evaluated outside the server.

## Data availability

**No data are included in this repository.** Individual-level NHIS data cannot be shared, and the exported validation-set predictions are patient-level records that may not be redistributed. Access to the NHIS database requires an approved application and analysis within the NHIS closed environment. The scripts are released so that every step can be inspected, and so that they can be rerun by researchers with approved access. File names below describe the inputs each script expects.

## Repository structure

```
01_server_pipeline/
  aosd_mortality_end_to_end_ml_pipeline_20260131.R   model development (NHIS server, R 4.0.5)
02_evaluation/                                        evaluation of exported predictions (R 4.3.3)
  20261126_workflow_comparison_bootstrap.R
  20261127_canonical_tables.R
  20261129_rank_stability_36.R
  20261127_coefficient_review.R
  20261129_tuning_criterion_check.R
03_figures/                                           figures (Python 3.13)
  make_figures.py
  make_suppl_figures.py
  requirements.txt
environment/                                          session information of both R environments
```

## 1. Model development (`01_server_pipeline/`)

The script is the version that was run on the NHIS server (2026-01-31). For release, comments were translated into English and two server paths were redacted; a token-level comparison with the executed script shows no other difference. It reads the analysis dataset `aosd_df_cl_20250929.csv` (not distributable) and performs:

- a 70/30 split stratified by outcome (seed 42) and 5-fold cross-validation repeated 5 times;
- six preprocessing recipes (three medication windows x two predictor scales), each with imputation, dummy encoding, SMOTE to a minority-to-majority ratio of 0.5 and standardisation;
- seven algorithms (unpenalised logistic regression, lasso, ridge, elastic net, random forest, XGBoost, radial support vector machine), giving 42 workflows;
- grid search, refitting on the development set (`last_fit`) and prediction of the validation set.

Outputs used in the article: validation-set predictions of the 42 workflows (`all_test_pred`), selected hyperparameters (`hyperparameters_all`), cross-validated metrics of every grid configuration (`cv_summary_all`) and standardised coefficients of the logistic workflows. Later sections of the script (candidate selection, SHAP, optimism bootstrap, subgroup analyses and top-model recalibration and decision curves) were exploratory and are **not** used in the article.

### Known issues (reported in the article)

1. **Tuning metric.** Configurations were selected by the cross-validated area under the precision-recall curve (`select_best(..., "pr_auc")`). Although `options(yardstick.event_level = "second")` is set, the cross-validated PR-AUC values in the server output (about 0.99) show that it was computed with survival as the positive class. All performance measures in the article were recomputed with death as the event (`02_evaluation/`). `20261129_tuning_criterion_check.R` quantifies the consequence.
2. **XGBoost grid.** `learn_rate(range = c(0.02, 0.15))` and `loss_reduction(range = c(0, 5))` were supplied on the natural scale to `dials` functions that interpret ranges on a log10 scale, so the grid spanned learning rates of 1.05-1.41 and minimum loss reductions of 1-100,000. Most configurations were constant predictors, and XGBoost was excluded from the comparison (Supplementary Table 6).
3. **SMOTE implementation.** `step_smote` follows `step_dummy`, so synthetic observations can take non-integer values for binary predictors; standardisation is estimated after over-sampling.
4. **Cluster label.** The two-group `cluster` variable is read from the analysis dataset; the run that produced it was not retained (Supplementary Methods 4).

## 2. Evaluation of exported predictions (`02_evaluation/`)

Run the scripts from one working directory that contains the input files, in this order:

| Order | Script | Inputs | Outputs (`wf_comparison_out/` or `coef_review_out/`) | Used for |
|---|---|---|---|---|
| 1 | `20261126_workflow_comparison_bootstrap.R` | `all_test_pred.csv` | T0-T7, `bootstrap_draws.rds`, F1-F5 | Paired outcome-stratified bootstrap (2,000 replicates), out-of-fold logistic recalibration re-estimated in every replicate, DeLong test, rank stability, fold-assignment sensitivity, calibration-failure decomposition, decision and PPV curves |
| 2 | `20261127_canonical_tables.R` | outputs of step 1 | T0b, T5b, T8 | T5b: recalibrated point estimates from risks averaged over 200 fold assignments (used in the article); T8: per-workflow table of record with bootstrap 95% confidence intervals |
| 3 | `20261129_rank_stability_36.R` | `bootstrap_draws.rds` | T3b | Rank intervals among the 36 compared workflows (Supplementary Fig. 1) |
| 4 | `20261127_coefficient_review.R` | `AOSD_ML_results_20260106.xlsx`, `20260102_res.xlsx`, `coef_ORridge_trans_1_20251203.csv` | C1, C2, F6 | Standardised coefficients and direction consistency (Fig. 4, Supplementary Table 13) |
| 5 | `20261129_tuning_criterion_check.R` | `20251210_res.xlsx` | T9 | Effect of the tuning criterion (Supplementary Methods 6) |
| 6 | `20261201_reporting_set.R` | `all_test_pred.csv`, T8 | `reporting_out/` R1-R3 | Core reporting set (Van Calster et al., Lancet Digit Health 2025): bootstrap 95% CIs for calibration-in-the-large and slope, post hoc prior correction (no validation-set outcomes), calibration curves with bootstrap bands (logistic and loess), predicted risk by outcome. Replays the bootstrap of step 1 exactly (same seed and call order) and checks it against T8 (Table 2, Fig. 2, Supplementary Tables 8–9, Supplementary Fig. 3) |
| 7 | `20261201_external_validation_sample_size.R` | `reporting_out/R3_risk_by_outcome.csv` | `reporting_out/R4` | Minimum sample size for a future external validation (Riley et al., Stat Med 2021): pmvalsampsize for O/E and C statistic; calibration slope and standardised net benefit from the observed linear predictor (Supplementary Methods 6) |
| 8 | `20261201_table2_summary_and_decision.R` | T8, T5b, T2, T7, R1, R3 | T10, T11 | Main-text Table 2 (ranges by algorithm and calibration pattern) and the decision-terms figures of the Discussion (percentage flagged before and after recalibration, deaths captured) |

`all_test_pred.csv` has one row per validation-set patient and workflow (1,448 x 42 rows) with columns `row_test`, `wf_id`, `model`, `recipe`, `ev.ou2` (1 = death within 1 year) and `.pred_1` (predicted probability of death). The bootstrap script takes about 15 minutes on one core.

## 3. Figures (`03_figures/`)

```
pip install -r 03_figures/requirements.txt
AOSD_WORKDIR=/path/to/working/directory python 03_figures/make_figures.py
AOSD_WORKDIR=/path/to/working/directory python 03_figures/make_suppl_figures.py
AOSD_WORKDIR=/path/to/working/directory python 03_figures/make_figure2_v2.py
```

The working directory must contain `all_test_pred.csv` and the outputs of `02_evaluation/`. Figures are written to `<working directory>/figures/` (PDF and PNG). For Supplementary Fig. 2, out-of-fold recalibration is recomputed with the same design (10 folds stratified by outcome). Fig. 2 and Supplementary Fig. 3 are drawn afterwards by `make_figure2_v2.py` from `reporting_out/` (step 6), which replaces the Fig. 2 written by `make_figures.py`. The figures use the Liberation Sans font; if it is unavailable, Matplotlib substitutes another sans-serif font.

## Software

- Model development: R 4.0.5 (Ubuntu 18.04.6) with tidymodels 1.0.0, recipes 1.1.1, themis 1.0.3, glmnet 2.0-16, ranger 0.14.1, kernlab 0.9-27 and xgboost 0.71.2 (`environment/sessionInfo_NHIS_server_R-4.0.5.txt`).
- Evaluation: R 4.3.3 (Ubuntu 24.04.5) with data.table 1.14.10, ggplot2 3.4.4, readxl and pmvalsampsize 0.1.0 (`environment/sessionInfo_evaluation_R-4.3.3.txt`).
- Figures: Python 3.13 with the packages in `03_figures/requirements.txt`.

## Licence

MIT (see `LICENSE`).
