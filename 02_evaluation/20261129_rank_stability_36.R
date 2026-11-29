###############################################################################
# AOSD one-year mortality - bootstrap rank intervals among the 36 compared
# workflows (XGBoost excluded; see Methods and Supplementary Table 6)
#
# Run AFTER 20261126_workflow_comparison_bootstrap.R (same folder), which
# writes wf_comparison_out/bootstrap_draws.rds. No new resampling is done:
# the 2,000 paired bootstrap replicates are re-ranked after the six XGBoost
# workflows are removed, so that ranks refer to the 36 compared workflows.
#
# Output : wf_comparison_out/T3b_rank_stability_36.csv
#          (Supplementary Fig. 1; Supplementary Table 13, last column)
#   lo, med, hi : 2.5th, 50th and 97.5th percentiles of the rank (1 = best)
#   pct1        : percentage of replicates in which the workflow ranked first
#
# Requirements: R >= 4.0, data.table
###############################################################################
suppressPackageStartupMessages(library(data.table))

x    <- readRDS("wf_comparison_out/bootstrap_draws.rds")
keep <- !grepl("^xgb_", x$wf_ids)                  # 36 compared workflows

T3b <- rbindlist(lapply(c("ROC", "PR", "IPA_rc"), function(m) {
  B  <- x$bm[[m]][, keep, drop = FALSE]
  Rk <- t(apply(-B, 1, rank, ties.method = "average"))   # 1 = best
  data.table(metric = m, wf_id = x$wf_ids[keep],
             lo   = apply(Rk, 2, quantile, 0.025),
             med  = apply(Rk, 2, median),
             hi   = apply(Rk, 2, quantile, 0.975),
             pct1 = colMeans(Rk == 1) * 100)
}))
fwrite(T3b, "wf_comparison_out/T3b_rank_stability_36.csv")

# workflows ranked first in at least one replicate (Supplementary Table 13)
print(T3b[, .(n_ever_rank1 = sum(pct1 > 0)), by = metric])
