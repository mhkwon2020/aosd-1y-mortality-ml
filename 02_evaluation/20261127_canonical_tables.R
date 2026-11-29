###############################################################################
# AOSD one-year mortality - canonical per-workflow tables (2026-11-27)
# Run AFTER 20261126_workflow_comparison_bootstrap.R (same folder), which
# writes wf_comparison_out/bootstrap_draws.rds and T6_calibration_mechanism.csv.
# Re-uses that script's functions and seeds; nothing is re-sampled differently.
# Parts 1 and 2 evaluate the first sections of that script (data, metric and
# recalibration functions, seeds) by parsing its source, so it must be in the
# same folder and unmodified.
# Outputs (wf_comparison_out/):
#   T0b_recalibrated_calibration.csv  CITL/slope after OOF recalibration (seed 42)
#   T5b_repeated_avg_metrics.csv      recalibrated metrics from predictions
#                                     averaged over 200 fold assignments
#   T8_wf42_canonical.csv             point estimates + percentile 95% CIs
#                                     (the per-workflow table of record).
#                                     Its recalibrated columns (IPA_rc,
#                                     NBrc*) are from the single seed-42 fold
#                                     assignment; recalibrated point estimates
#                                     in the article are taken from T5b, with
#                                     confidence intervals from T8.
# Requirements: R >= 4.0, data.table, ggplot2 (loaded by the sourced sections)
###############################################################################
## Part 1 - T0b ---------------------------------------------------------
src <- readLines("20261126_workflow_comparison_bootstrap.R")
end <- grep("^## 6\\. Sensitivity", src) - 1
st  <- grep("^citl_slope <- function", src)
eval(parse(text = src[1:end]))
eval(parse(text = src[st:(st+4)]))
cs <- t(sapply(seq_along(wf_ids), function(j) if (noninf[j]) c(CITL=NA, slope=NA) else citl_slope(Prc0[, j], yv)))
out <- data.table(wf_id = wf_ids, CITL_rc = cs[,1], slope_rc = cs[,2], IPA_rc = point$IPA_rc[match(wf_ids, point$wf_id)])
fwrite(out, "wf_comparison_out/T0b_recalibrated_calibration.csv")
print(out[wf_id %in% c("glmnet_trans_3","lasso_basic_3","glmnet_basic_3")])
cat("slope_rc range (informative):", range(out$slope_rc, na.rm=TRUE), "\n")

rm(list = setdiff(ls(), character(0)))
## Part 2 - T5b ---------------------------------------------------------
src <- readLines("20261126_workflow_comparison_bootstrap.R")
e6 <- grep("^n_pos <- rowSums", src) - 1
eval(parse(text = src[1:e6]))
st <- grep("^citl_slope <- function", src); eval(parse(text = src[st:(st+4)]))
Pav <- Prc_sum / N_FOLDSEED; colnames(Pav) <- wf_ids
m <- all_metrics(yv, P, Pav)
cs <- t(sapply(seq_along(wf_ids), function(j) if (noninf[j]) c(CITL=NA, slope=NA) else citl_slope(Pav[, j], yv)))
out <- data.table(wf_id = wf_ids, as.data.table(m)[, .(IPA_rc, NBrc1, NBrc2, NBrc3, NBrc5)], NBrc10 = nb_vec(yv, Pav, 0.10), NBrc30 = nb_vec(yv, Pav, 0.30), CITL_rc = cs[,1], slope_rc = cs[,2])
fwrite(out, "wf_comparison_out/T5b_repeated_avg_metrics.csv")
cat("IPA_rc>0:", sum(out$IPA_rc > 0), " best:", out$wf_id[which.max(out$IPA_rc)], max(out$IPA_rc), "\n")
for (v in c("NBrc1","NBrc2","NBrc3","NBrc5")) cat(v, "best", out$wf_id[which.max(out[[v]])], max(out[[v]]), "\n")
print(out[wf_id %in% c("glmnet_trans_3","lasso_basic_3")])

rm(list = setdiff(ls(), character(0)))
## Part 3 - T8 ----------------------------------------------------------
suppressPackageStartupMessages(library(data.table))
x <- readRDS("wf_comparison_out/bootstrap_draws.rds")
pt <- as.data.table(x$point); ids <- x$wf_ids
ci <- rbindlist(lapply(names(x$bm), function(m) {
  q <- apply(x$bm[[m]], 2, quantile, c(.025,.975), na.rm=TRUE)
  data.table(wf_id = ids, metric = m, lo = q[1,], hi = q[2,])
}))
ciw <- dcast(ci, wf_id ~ metric, value.var = c("lo","hi"))
t6 <- fread("wf_comparison_out/T6_calibration_mechanism.csv")
t0b <- fread("wf_comparison_out/T0b_recalibrated_calibration.csv")
out <- merge(pt, ciw, by="wf_id", sort=FALSE)
out <- merge(out, t6[, .(wf_id, CITL, slope, mean_pred, pattern)], by="wf_id", sort=FALSE)
out <- merge(out, t0b[, .(wf_id, CITL_rc, slope_rc)], by="wf_id", sort=FALSE)
setcolorder(out, c("wf_id","model","recipe","noninformative"))
fwrite(out, "wf_comparison_out/T8_wf42_canonical.csv")
cat(names(out), "\n"); print(out[wf_id %in% c("lasso_basic_3","xgb_basic_3","glmnet_trans_3"), .(wf_id, ROC, lo_ROC, hi_ROC, PR, lo_PR, hi_PR, IPA_rc, lo_IPA_rc, hi_IPA_rc, CITL, slope, CITL_rc, slope_rc)])
