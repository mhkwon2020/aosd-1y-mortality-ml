###############################################################################
# AOSD one-year mortality - effect of the tuning criterion on the selected
# hyperparameter configuration (Supplementary Methods 6)
#
# The server pipeline selected, for each workflow, the configuration with the
# highest cross-validated area under the precision-recall curve (PR-AUC),
# which yardstick computed with survival as the positive class. ROC-AUC is
# symmetric in the choice of positive class, so the cross-validated ROC-AUC
# can be used to ask how much discrimination was lost by that choice.
#
# Input  : 20251210_res.xlsx, sheet "cv_summary_all_20251210"
#          (cross-validated metrics of every grid configuration, exported from
#          the NHIS server; 5-fold cross-validation repeated 5 times)
# Output : wf_comparison_out/T9_tuning_criterion_check.csv, one row per tuned
#          workflow:
#   n_cfg        number of grid configurations
#   same         TRUE if the PR-AUC-selected configuration is also the
#                configuration with the highest cross-validated ROC-AUC
#   roc_at_prsel cross-validated ROC-AUC of the PR-AUC-selected configuration
#   roc_best     highest cross-validated ROC-AUC in the grid
#   se           standard error of ROC-AUC at the ROC-AUC-best configuration
#   pr_range     range of cross-validated PR-AUC across the grid
#   pr_se        standard error of PR-AUC at the selected configuration
#   roc_range    range of cross-validated ROC-AUC across the grid
#   loss         roc_best - roc_at_prsel
#   loss_in_se   loss / se
#
# Requirements: R >= 4.0, readxl, data.table
###############################################################################
suppressPackageStartupMessages({ library(readxl); library(data.table) })

cv <- as.data.table(read_excel("20251210_res.xlsx", sheet = "cv_summary_all_20251210"))

T9 <- rbindlist(lapply(split(cv, cv$wf_id), function(g) {
  pr  <- g[.metric == "pr_auc"]
  roc <- g[.metric == "roc_auc"][match(pr$.config, .config)]
  if (nrow(pr) < 2) return(NULL)                     # untuned workflows (glm)
  # which.max takes the first configuration when values are tied, as
  # tune::select_best did on the server; the configurations identified here
  # match the exported selected hyperparameters (hyperparameters_all) for all
  # 36 tuned workflows.
  ps <- which.max(pr$mean)                           # selected configuration
  rb <- which.max(roc$mean)                          # ROC-AUC-best configuration
  loss <- roc$mean[rb] - roc$mean[ps]
  data.table(wf = g$wf_id[1], n_cfg = nrow(pr),
             same = pr$.config[ps] == roc$.config[rb],
             roc_at_prsel = roc$mean[ps], roc_best = roc$mean[rb],
             se = roc$std_err[rb],
             pr_range = max(pr$mean) - min(pr$mean), pr_se = pr$std_err[ps],
             roc_range = max(roc$mean) - min(roc$mean),
             loss = loss, loss_in_se = loss / roc$std_err[rb])
}))
setorder(T9, wf)
fwrite(T9, "wf_comparison_out/T9_tuning_criterion_check.csv")

# workflows other than XGBoost whose loss is within one standard error
print(T9[!grepl("^xgb_", wf), .(n = .N, within_1se = sum(loss_in_se <= 1))])
