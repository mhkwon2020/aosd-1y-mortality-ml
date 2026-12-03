###############################################################################
# AOSD one-year mortality - main-text Table 2 (summary by algorithm and
# calibration pattern) and the decision-terms figures in Discussion paragraph 4.
#
# Inputs (outputs of earlier steps; no model is refitted, nothing is re-run on
# the NHIS server):
#   wf_comparison_out/T8_wf42_canonical.csv   point estimates, CIs, pattern
#   wf_comparison_out/T5b_repeated_avg_metrics.csv  recalibrated IPA (200 fold assignments)
#   wf_comparison_out/T2_vs_best_detail.csv   paired comparison with the best ROC-AUC
#   wf_comparison_out/T7_decision_curves.csv  net benefit, PPV, % flagged after recalibration
#   reporting_out/R1_calibration_prior_correction.csv  prior-corrected IPA and CI
#   reporting_out/R3_risk_by_outcome.csv      uncalibrated predicted risks (4 workflows)
# Outputs:
#   wf_comparison_out/T10_table2_summary.csv
#   wf_comparison_out/T11_decision_terms.csv
###############################################################################
suppressPackageStartupMessages(library(data.table))
IN <- "wf_comparison_out"; RO <- "reporting_out"

T8  <- fread(file.path(IN, "T8_wf42_canonical.csv"))[model != "xgb"]
T5b <- fread(file.path(IN, "T5b_repeated_avg_metrics.csv"))
T2  <- fread(file.path(IN, "T2_vs_best_detail.csv"))[metric == "ROC"]
T7  <- fread(file.path(IN, "T7_decision_curves.csv"))
R1  <- fread(file.path(RO, "R1_calibration_prior_correction.csv"))
R3  <- fread(file.path(RO, "R3_risk_by_outcome.csv"))

d <- merge(T8[, .(wf_id, model, recipe, ROC, CITL, slope, IPA)],
           T5b[, .(wf_id, IPA_rc)], by = "wf_id")
best <- T2$best_wf[1]
d <- merge(d, T2[, .(wf_id, indist = indistinguishable)], by = "wf_id", all.x = TRUE)
d[wf_id == best, indist := TRUE]                       # the best is counted in its own row
d <- merge(d, R1[, .(wf_id, pc_lo = lo_IPA_pc)], by = "wf_id")
d <- merge(d, T7[abs(threshold - 0.01) < 1e-9, .(wf_id, nb1_conf = NB_rc_exceeds_default_CI)], by = "wf_id")
d[, scale := ifelse(grepl("^basic", recipe), "original", "transformed")]
d[, group := fcase(model == "lasso", "Lasso", model == "glmnet", "Elastic net", model == "ridge", "Ridge",
                   model == "svm" & scale == "transformed", "SVM, transformed",
                   model == "glm", "Unpenalised LR", model == "rf", "Random forest",
                   model == "svm" & scale == "original", "SVM, original")]
ORDER <- c("Lasso", "Elastic net", "Ridge", "SVM, transformed", "Unpenalised LR", "Random forest", "SVM, original")

summ <- function(x, g) x[, .(group = g, n = .N,
  ROC_min = min(ROC), ROC_max = max(ROC), not_distinguishable = sum(indist),
  CITL_min = min(CITL), CITL_max = max(CITL), slope_min = min(slope), slope_max = max(slope),
  IPA_raw_min = min(IPA), IPA_raw_max = max(IPA), IPA_rc_min = min(IPA_rc), IPA_rc_max = max(IPA_rc),
  prior_corr_lo_above0 = sum(pc_lo > 0), nb1_above_default = sum(nb1_conf))]
T10 <- rbind(rbindlist(lapply(ORDER, function(g) summ(d[group == g], g))), summ(d, "All"))
fwrite(T10, file.path(IN, "T10_table2_summary.csv"))

# Decision terms: best ROC-AUC workflow (lasso, 3-month window, original scale)
y  <- R3[wf_id == best, death]; raw <- R3[wf_id == best, raw]; n <- length(y)
dec <- rbindlist(lapply(c(0.01, 0.02, 0.05, 0.10), function(t) {
  r <- T7[wf_id == best & abs(threshold - t) < 1e-9]
  data.table(wf_id = best, threshold = t,
             flagged_pct_uncal = 100 * mean(raw >= t),
             deaths_flagged_uncal = sum(raw >= t & y == 1),
             NB_uncal_per1000 = r$NB_raw, NB_treat_all_per1000 = r$NB_treat_all,
             flagged_pct_recal = r$flagged_pct_rc, PPV_recal = r$PPV_rc, NB_recal_per1000 = r$NB_rc,
             deaths_flagged_recal = round(r$PPV_rc * r$flagged_pct_rc / 100 * n),
             deaths_total = sum(y),
             sNB_recal = r$NB_rc / 1000 / mean(y))
}))
fwrite(dec, file.path(IN, "T11_decision_terms.csv"))
print(T10, digits = 4); print(dec, digits = 4)
