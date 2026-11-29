###############################################################################
# AOSD one-year mortality - coefficient review across the exported logistic-
# family workflows
#
# Question: are the directions of association stable across model
# specifications, so that the explanatory part of the paper does not depend on
# the former shortlist (which had been selected with a survival-oriented
# PR-AUC gate)?
#
# Inputs (exports from the NHIS analysis server; same run as all_test_pred.csv,
# verified: identical held-out predictions, max difference 5e-10)
#   AOSD_ML_results_20260106.xlsx : glm / glmnet / lasso / ridge  (recipe basic_1)
#   20260102_res.xlsx             : ridge_basic_2, ridge_trans_2, glmnet_trans_3
#   coef_ORridge_trans_1_20251203.csv : ridge_trans_1 (export of the 2025-12-03 run;
#     logistic-family workflows are deterministic across the 12-03 and final
#     runs: held-out ROC identical to 1e-15 and identical tuned penalty 0.94267)
# Coefficients are on the standardised predictor scale (recipes:
# step_normalize), log-odds of DEATH (second factor level). The glm sheet holds
# odds ratios and is log-transformed here. No intercepts were exported.
#
# Outputs (OUT_DIR): C1_coef_matrix.csv, C2_coef_consistency.csv,
#                    F6_coef_heatmap.(png|pdf)
#
# Interpretation rules (2026-11-27)
#   * Models were trained on SMOTE-augmented data. SMOTE mainly shifts the
#     intercept; the calibration slopes of the penalised models (1.2-3.9
#     across all 18; 1.2-2.4 for the seven reviewed here) show the
#     coefficients are uniformly shrunk. Signs and relative order are
#     therefore interpretable; magnitudes are NOT odds ratios.
#   * Agreement across models fitted to the same development data is
#     robustness to specification, not independent replication, and gives no
#     sampling uncertainty (bootstrap re-fitting is not possible).
#   * glm_basic_1 shows quasi-separation (SE 42-517 on the log scale for
#     several comorbidities); it is tabulated but excluded from the
#     consistency summary.
#
# Requirements: R >= 4.0, readxl, data.table, ggplot2
###############################################################################

suppressPackageStartupMessages({ library(readxl); library(data.table); library(ggplot2) })

F_0106  <- "AOSD_ML_results_20260106.xlsx"
F_0102  <- "20260102_res.xlsx"
F_1203  <- "coef_ORridge_trans_1_20251203.csv"
OUT_DIR <- "coef_review_out"
dir.create(OUT_DIR, showWarnings = FALSE)

spec <- data.table(
  wf_id  = c("glm_basic_1", "glmnet_basic_1", "lasso_basic_1", "ridge_basic_1",
             "ridge_basic_2", "ridge_trans_2", "glmnet_trans_3", "ridge_trans_1"),
  file   = c(rep(F_0106, 4), rep(F_0102, 3), F_1203),
  sheet  = c("coef_OR_glm_basic_1__logistic_r", "coef_OR_glmnet_basic_1__logisti",
             "coef_OR_lasso_basic_1__logistic", "coef_OR_ridge_basic_1__logistic",
             "coef_OR_ridge_basic_2_202560102", "coef_OR_ridge_trans_2_202560102",
             "coef_OR_glmnet_trans_3_20256010", NA),
  scale  = c("OR", rep("logodds", 7)),
  family = c("glm", "glmnet", "lasso", "ridge", "ridge", "ridge", "glmnet", "ridge"),
  # how the workflow entered the export: same recipe across all four logistic
  # families (design-based) vs former shortlist (survival-oriented PR-AUC gate)
  origin = c(rep("basic_1 across families", 4), rep("former shortlist", 3), "12-03 export")
)

read_one <- function(i) {
  d <- if (grepl("\\.csv$", spec$file[i])) fread(spec$file[i]) else
         as.data.table(read_excel(spec$file[i], sheet = spec$sheet[i]))
  setnames(d, intersect(c("Predictor", "term"), names(d))[1], "term")
  d[, beta := if (spec$scale[i] == "OR") log(estimate) else estimate]
  d[, `:=`(wf_id = spec$wf_id[i], se = if ("std.error" %in% names(d)) std.error else NA_real_)]
  d[, .(wf_id, term, beta, se)]
}
coef <- rbindlist(lapply(seq_len(nrow(spec)), read_one))
coef <- merge(coef, spec[, .(wf_id, family, origin)], by = "wf_id")

labels <- c(
  age.n = "Age", bmi.n = "BMI", CCI_score = "CCI score", out.n = "Outpatient visits, 1st month",
  bed.n = "Inpatient admissions, 1st month", dsb_X1 = "Disability", smk_X2 = "Former smoker",
  smk_X3 = "Current smoker", nhis1_X1 = "Medical Aid beneficiary",
  sex_X2 = "Female sex", cluster_X2 = "Cluster 2", MAS_X1 = "MAS",
  PUD_X1 = "Peptic ulcer", COPD_X1 = "Chronic pulmonary disease",
  LDMD_X1 = "Mild liver disease", LDMS_X1 = "Moderate/severe liver disease",
  DMNC_X1 = "Diabetes without complications", DMYC_X1 = "Diabetes with complications",
  PVD_X1 = "Peripheral vascular disease", CBVD_X1 = "Cerebrovascular disease",
  CHF_X1 = "Heart failure", DEM_X1 = "Dementia", PARA_X1 = "Hemi-/paraplegia",
  MI_X1 = "Myocardial infarction", KD_X1 = "Renal disease", AIDS_X1 = "HIV/AIDS",
  steroid_mo1 = "Glucocorticoid, 1 mo", steroid_mo3 = "Glucocorticoid, 3 mo",
  cs_mo1 = "csDMARD, 1 mo", cs_mo3 = "csDMARD, 3 mo", is_mo1 = "Immunosuppressant, 1 mo",
  is_mo3 = "Immunosuppressant, 3 mo", b_mo1 = "bDMARD, 1 mo", b_mo3 = "bDMARD, 3 mo",
  nsaids_mo1 = "NSAID, 1 mo", nsaids_mo3 = "NSAID, 3 mo")
coef[, label := labels[term]]
stopifnot(!anyNA(coef$label))

## C1: wide matrix ----------------------------------------------------------
C1 <- dcast(coef, term + label ~ wf_id, value.var = "beta")
setcolorder(C1, c("term", "label", spec$wf_id))
fwrite(C1, file.path(OUT_DIR, "C1_coef_matrix.csv"))

## C2: consistency across the seven penalised workflows ----------------------
pen    <- coef[family != "glm"]
sparse <- c("glmnet_basic_1", "lasso_basic_1", "glmnet_trans_3")
C2 <- pen[, .(
  n_available         = .N,
  n_nonzero           = sum(beta != 0),
  n_positive          = sum(beta > 0),
  n_negative          = sum(beta < 0),
  sparse_available    = sum(wf_id %in% sparse),
  sparse_selected     = sum(wf_id %in% sparse & beta != 0),
  ridge_basic_1       = beta[wf_id == "ridge_basic_1"],
  basic1_families_pos = sum(wf_id %in% c("glmnet_basic_1", "lasso_basic_1", "ridge_basic_1") & beta > 0),
  basic1_families_neg = sum(wf_id %in% c("glmnet_basic_1", "lasso_basic_1", "ridge_basic_1") & beta < 0)
), by = .(term, label)]
C2[, sign_consistent := n_positive == 0 | n_negative == 0]
C2[, direction := fifelse(n_positive > 0 & n_negative == 0, "+",
                   fifelse(n_negative > 0 & n_positive == 0, "-", "mixed"))]
C2[, core := sign_consistent & sparse_selected == sparse_available & sparse_available > 0]
glm_dt <- coef[family == "glm", .(term, glm_logOR = beta, glm_se = se)]
C2 <- merge(C2, glm_dt, by = "term", all.x = TRUE)
C2[, glm_unstable := !is.na(glm_se) & glm_se > 10]
C2[, glm_sign_disagrees := !is.na(glm_logOR) & direction != "mixed" &
       sign(glm_logOR) != fifelse(direction == "+", 1, -1)]
setorder(C2, -core, -ridge_basic_1)
fwrite(C2, file.path(OUT_DIR, "C2_coef_consistency.csv"))

cat("Predictors:", nrow(C2), "| sign-consistent across penalised models:", sum(C2$sign_consistent),
    "| core (selected by every sparse model where available, consistent sign):", sum(C2$core), "\n")
print(C2[core == TRUE, .(label, direction, sparse_selected, sparse_available, ridge_basic_1)])
cat("glm_basic_1: unstable terms (SE > 10):", sum(C2$glm_unstable, na.rm = TRUE),
    "| sign disagrees with penalised consensus:", sum(C2$glm_sign_disagrees, na.rm = TRUE), "\n")

## F6: heatmap ----------------------------------------------------------------
ord <- C2[order(core, ridge_basic_1)]$label
hm  <- copy(coef)[, label := factor(label, ord)]
hm[, wf_id := factor(wf_id, spec$wf_id)]
hm[, shown := fifelse(family == "glm", NA_real_, beta)]
hm[, txt := fifelse(beta == 0, "0", sprintf("%.2f", beta))]
p6 <- ggplot(hm, aes(x = wf_id, y = label, fill = shown)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = txt), size = 2.2) +
  scale_fill_gradient2("Standardised\ncoefficient\n(log-odds, per SD)", low = "#4C72B0", mid = "white",
                       high = "#C44E52", midpoint = 0, na.value = "grey90", limits = c(-0.85, 0.85),
                       oob = scales::squish) +
  geom_vline(xintercept = c(1.5, 4.5, 7.5), colour = "grey30", linewidth = 0.4) +
  labs(x = NULL, y = NULL,
       caption = paste("Grey column: unpenalised logistic regression (quasi-separation; shown for reference, not interpreted).",
                       "Columns 2-4: recipe basic_1 across penalised families; 5-7: former shortlist; 8: ridge_trans_1 (12-03 export, same model).",
                       "Blank cells: predictor not in that recipe. Coefficients from SMOTE-trained models: signs and order",
                       "are interpretable, magnitudes are not odds ratios.", sep = "\n")) +
  theme_bw(base_size = 8) + theme(axis.text.x = element_text(angle = 35, hjust = 1),
                                  panel.grid = element_blank(), plot.caption = element_text(hjust = 0))
ggsave(file.path(OUT_DIR, "F6_coef_heatmap.png"), p6, width = 7.5, height = 8.5, dpi = 300)
ggsave(file.path(OUT_DIR, "F6_coef_heatmap.pdf"), p6, width = 7.5, height = 8.5)
writeLines(capture.output(sessionInfo()), file.path(OUT_DIR, "sessionInfo.txt"))
