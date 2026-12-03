###############################################################################
# AOSD one-year mortality - are the 42 workflows statistically distinguishable?
#
# Analyses (letters are used in the names of the output files):
#   (A) HORIZONTAL  : between-workflow differences on the held-out set
#                     (paired, against the best workflow for each metric)
#   (B) RANK        : stability of workflow rankings under resampling
#   (C) VERTICAL    : within-workflow gain from logistic recalibration
#   (S) SENSITIVITY : dependence of recalibrated IPA on the fold assignment
#                     used for out-of-fold recalibration
#   (D) DECISION     : full decision curves and PPV curves with bootstrap
#                     intervals (recalibrated), thresholds 0.5%-30%
#   (E) MECHANISM    : how each workflow fails calibration - is a pure
#                     intercept shift (prior-shift correction) enough, or is a
#                     slope also needed?
#
# Input  : all_test_pred.csv  (42 workflows x 1,448 held-out patients, 15 deaths;
#          the held-out set is the validation set of the article)
#          columns used: row_test, wf_id, model, recipe, ev.ou2 (1 = death), .pred_1
# Output : OUT_DIR/ T1_vs_best_summary.csv, T2_vs_best_detail.csv,
#                   T3_rank_stability.csv,   T4_recalibration_gain.csv,
#                   T5_recal_fold_sensitivity.csv, T0_point_check.csv
#                   F1_rank_intervals.(png|pdf), F2_recalibration_gain.(png|pdf),
#                   F3_recal_fold_sensitivity.(png|pdf)
#                   T6_calibration_mechanism.csv, T7_decision_curves.csv,
#                   F4_dca_recalibrated.(png|pdf), F5_ppv_recalibrated.(png|pdf)
#                   T4_summary.csv, T5_note.txt, T7_summary.csv,
#                   bootstrap_draws.rds (used by the later scripts), sessionInfo.txt
#
# Design decisions (2026-11-26)
#   * Outcome-stratified paired bootstrap, B = 2,000: deaths (15) and survivors
#     (1,433) resampled separately; all 42 workflows evaluated on the SAME
#     resample, so every comparison is paired.
#   * Recalibration is RE-ESTIMATED inside every bootstrap replicate
#     (10-fold out-of-fold logistic recalibration, folds assigned at the level
#     of the original patient so that a duplicated patient never sits in both
#     the fitting and the predicted fold). This propagates the uncertainty of
#     the recalibration parameters, which a fixed recalibrated vector ignores.
#   * Percentile 95% intervals. A workflow is "indistinguishable from the best"
#     when the 95% interval of the paired difference includes 0. No
#     multiplicity adjustment: unadjusted intervals are the stricter test for
#     the claim that workflows are NOT distinguishable.
#   * ROC-AUC additionally compared with the paired DeLong test.
#   * PR-AUC = average precision (step-wise, tied predictions grouped).
#   * Net benefit reported x1000 (net true positives per 1,000 patients).
#
# Requirements: R >= 4.0, data.table, ggplot2 (base R otherwise)
###############################################################################

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

## 0. Settings ----------------------------------------------------------------
IN_FILE  <- "all_test_pred.csv"
OUT_DIR  <- "wf_comparison_out"
B        <- 2000                       # bootstrap replicates
K        <- 10                         # folds for out-of-fold recalibration
SEED     <- 42
N_FOLDSEED <- 200                      # fold assignments for sensitivity (S)
THS      <- c(0.01, 0.02, 0.03, 0.05)  # pre-specified NB thresholds
THS_GRID <- seq(0.005, 0.30, by = 0.005) # decision-curve grid (D)
N_DECOMP <- 50                         # fold assignments averaged in (E)
METRICS_A <- c("ROC", "PR", "IPA", "IPA_rc",
               paste0("NBrc", THS * 100))        # metrics for (A) and (B)
dir.create(OUT_DIR, showWarnings = FALSE)

## 1. Data --------------------------------------------------------------------
d <- fread(IN_FILE, encoding = "UTF-8")
setnames(d, names(d), sub("^\ufeff", "", names(d)))   # drop a byte-order mark, if any
wf_info <- unique(d[, .(wf_id, model, recipe)])
wf_ids  <- wf_info$wf_id
P <- as.matrix(dcast(d, row_test ~ wf_id, value.var = ".pred_1")[, ..wf_ids])
yv <- unique(d[, .(row_test, ev.ou2)])[order(row_test)]$ev.ou2
stopifnot(nrow(P) == 1448, sum(yv) == 15, ncol(P) == 42)
P   <- pmin(pmax(P, 1e-9), 1 - 1e-9)
n   <- length(yv); PREV <- mean(yv); BRIER_NULL <- PREV * (1 - PREV)
# BRIER_NULL and NB_ALL are also valid inside the bootstrap: the resampling is
# stratified by outcome, so every replicate keeps 15 deaths and 1,433 survivors.
NB_ALL <- sapply(THS, function(t) (PREV - (1 - PREV) * t / (1 - t)) * 1000)
names(NB_ALL) <- paste0("NBall", THS * 100)
# constant predictors (no discrimination at all) are flagged, not dropped
noninf <- apply(P, 2, function(p) length(unique(p)) == 1)

## 2. Metric functions (vectorised over workflows) ----------------------------
logit <- function(p) log(p / (1 - p))
expit <- function(x) 1 / (1 + exp(-x))

roc_vec <- function(y, P) {                  # Mann-Whitney with mid-ranks
  n1 <- sum(y); n0 <- length(y) - n1
  R  <- apply(P, 2, rank)
  (colSums(R[y == 1, , drop = FALSE]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
ap1 <- function(y, p) {                      # average precision, ties grouped
  o <- order(-p); ps <- p[o]; ys <- y[o]
  tp <- cumsum(ys); fp <- cumsum(1 - ys)
  last <- c(diff(ps) != 0, TRUE)
  tp <- tp[last]; fp <- fp[last]
  rec <- tp / sum(y); prec <- tp / (tp + fp)
  sum(diff(c(0, rec)) * prec)
}
ap_vec  <- function(y, P) apply(P, 2, function(p) ap1(y, p))
ipa_vec <- function(y, P) 1 - colMeans((P - y)^2) / BRIER_NULL
nb_vec  <- function(y, P, t) {
  f <- P >= t
  (colSums(f & y == 1) - colSums(f & y == 0) * t / (1 - t)) / length(y) * 1000
}

## 3. Recalibration -----------------------------------------------------------
# batched two-parameter logistic fit for all workflows at once (Newton),
#     tiny ridge on the slope so that constant predictors stay finite
fit2 <- function(X, y, iters = 30, ridge = 1e-6) {
  k <- ncol(X); a <- rep(qlogis(min(max(mean(y), 1e-4), 1 - 1e-4)), k); b <- rep(0, k)
  for (it in seq_len(iters)) {
    eta <- pmin(pmax(sweep(X, 2, b, `*`) + rep(a, each = nrow(X)), -30), 30)
    mu  <- expit(eta); w <- mu * (1 - mu) + 1e-12; r <- y - mu
    g0 <- colSums(r); g1 <- colSums(r * X) - ridge * b
    h00 <- colSums(w); h01 <- colSums(w * X); h11 <- colSums(w * X^2) + ridge
    det <- pmax(h00 * h11 - h01^2, 1e-12)
    da <- (h11 * g0 - h01 * g1) / det; db <- (h00 * g1 - h01 * g0) / det
    st <- pmax(1, pmax(abs(da), abs(db)) / 5)
    a <- a + da / st; b <- b + db / st
    if (max(abs(da) + abs(db)) < 1e-8) break
  }
  list(a = a, b = b)
}
# Out-of-fold logistic recalibration, folds stratified by outcome and assigned
# per ORIGINAL patient (groups), so that a patient duplicated by the bootstrap
# never sits in both the fitting and the predicted fold. With 15 deaths and
# k = 10 stratified folds, each fold holds 1-2 deaths. (With predictions averaged
# over 200 fold assignments, unstratified folds give 33 rather than 34 of 42
# workflows with IPA_rc > 0; with the single seed-42 assignment both give 33.)
cv_recal_grouped <- function(P, y, groups, k = K) {
  LP <- logit(P); out <- P
  ug <- unique(groups); yg <- y[match(ug, groups)]
  fa <- integer(length(ug))
  for (cl in 0:1) {
    w <- which(yg == cl)
    fa[w] <- sample(rep_len(sample(1:k), length(w)))
  }
  fold <- fa[match(groups, ug)]
  for (i in 1:k) {
    tr <- fold != i; te <- !tr
    if (!any(te)) next
    f <- fit2(LP[tr, , drop = FALSE], y[tr])
    out[te, ] <- expit(pmin(pmax(sweep(LP[te, , drop = FALSE], 2, f$b, `*`) +
                                   rep(f$a, each = sum(te)), -30), 30))
  }
  pmin(pmax(out, 1e-9), 1 - 1e-9)
}

all_metrics <- function(y, P, Prc) {
  c(list(ROC = roc_vec(y, P), PR = ap_vec(y, P),
         IPA = ipa_vec(y, P), IPA_rc = ipa_vec(y, Prc)),
    setNames(lapply(THS, function(t) nb_vec(y, P,   t)), paste0("NBraw", THS * 100)),
    setNames(lapply(THS, function(t) nb_vec(y, Prc, t)), paste0("NBrc",  THS * 100)))
}

# full decision-curve grid: returns matrices (thresholds x workflows)
grid_metrics <- function(y, P, Prc) {
  f1 <- function(Q) {
    nb  <- t(sapply(THS_GRID, function(t) nb_vec(y, Q, t)))
    ppv <- t(sapply(THS_GRID, function(t) {
      f <- Q >= t; tp <- colSums(f & y == 1); k <- colSums(f)
      ifelse(k > 0, tp / k, NA_real_)
    }))
    flag <- t(sapply(THS_GRID, function(t) colMeans(Q >= t) * 100))
    list(nb = nb, ppv = ppv, flag = flag)
  }
  r <- f1(P); c <- f1(Prc)
  list(NBraw = r$nb, NBrc = c$nb, PPVraw = r$ppv, PPVrc = c$ppv, FLAGrc = c$flag)
}

## 4. Paired DeLong test (DeLong 1988; fast placements) ------------------------
delong_paired <- function(y, p1, p2) {
  pos <- y == 1; m <- sum(pos); nn <- sum(!pos)
  place <- function(p) {
    x <- p[pos]; z <- p[!pos]
    V10 <- sapply(x, function(v) mean((v > z) + 0.5 * (v == z)))
    V01 <- sapply(z, function(v) mean((x > v) + 0.5 * (x == v)))
    list(V10 = V10, V01 = V01, auc = mean(V10))
  }
  a <- place(p1); b <- place(p2)
  S10 <- cov(cbind(a$V10, b$V10)); S01 <- cov(cbind(a$V01, b$V01))
  S <- S10 / m + S01 / nn
  v <- S[1, 1] + S[2, 2] - 2 * S[1, 2]
  dlt <- a$auc - b$auc
  c(diff = dlt, se = sqrt(v), p = if (v > 0) 2 * pnorm(-abs(dlt) / sqrt(v)) else NA)
}

## 5. Point estimates and reproduction check ----------------------------------
set.seed(SEED)
Prc0 <- cv_recal_grouped(P, yv, seq_len(n))    # single assignment = main analysis
colnames(Prc0) <- wf_ids
pt <- all_metrics(yv, P, Prc0)
point <- data.table(wf_id = wf_ids, as.data.table(pt), noninformative = noninf)
point <- merge(wf_info, point, by = "wf_id", sort = FALSE)
fwrite(point, file.path(OUT_DIR, "T0_point_check.csv"))
cat("IPA_rc > 0 (single fold assignment, seed 42):", sum(point$IPA_rc > 0), "/ 42\n")

## 6. Sensitivity of recalibrated IPA to the fold assignment (S) ---------------
set.seed(SEED + 1)
Prc_sum <- 0 * P
ipa_fs <- t(replicate(N_FOLDSEED, {
  pr <- cv_recal_grouped(P, yv, seq_len(n)); Prc_sum <<- Prc_sum + pr; ipa_vec(yv, pr)
}))
colnames(ipa_fs) <- wf_ids
ipa_repeated <- ipa_vec(yv, Prc_sum / N_FOLDSEED)   # repeated-CV (averaged) estimate
n_pos <- rowSums(ipa_fs > 0)
T5 <- data.table(wf_id = wf_ids,
                 IPA_rc_single = point$IPA_rc,
                 IPA_rc_repeated_avg = ipa_repeated,
                 IPA_rc_median = apply(ipa_fs, 2, median),
                 IPA_rc_min = apply(ipa_fs, 2, min),
                 IPA_rc_max = apply(ipa_fs, 2, max),
                 pct_assignments_positive = colMeans(ipa_fs > 0) * 100)
T5 <- merge(wf_info, T5, by = "wf_id", sort = FALSE)
attr_line <- sprintf("Number of workflows with IPA_rc > 0 across %d fold assignments: median %d (range %d-%d)",
                     N_FOLDSEED, median(n_pos), min(n_pos), max(n_pos))
cat(attr_line, "\n")
fwrite(T5, file.path(OUT_DIR, "T5_recal_fold_sensitivity.csv"))
attr_line <- c(attr_line, sprintf("Repeated-CV averaged estimate: %d / 42 workflows with IPA_rc > 0; best %s (%.4f)",
                 sum(ipa_repeated > 0), wf_ids[which.max(ipa_repeated)], max(ipa_repeated)))
cat(attr_line[2], "\n")
writeLines(attr_line, file.path(OUT_DIR, "T5_note.txt"))

## 7. Outcome-stratified paired bootstrap --------------------------------------
idx1 <- which(yv == 1); idx0 <- which(yv == 0)
set.seed(SEED)
t0 <- Sys.time()
boot <- vector("list", B)
G <- lapply(c(NBrc = 1, PPVrc = 1, FLAGrc = 1), function(z)
  array(NA_real_, c(B, length(THS_GRID), ncol(P))))
for (b in seq_len(B)) {
  s  <- c(sample(idx1, length(idx1), TRUE), sample(idx0, length(idx0), TRUE))
  ys <- yv[s]; Ps <- P[s, , drop = FALSE]
  Prc <- cv_recal_grouped(Ps, ys, groups = s)
  boot[[b]] <- all_metrics(ys, Ps, Prc)
  gm <- grid_metrics(ys, Ps, Prc)
  G$NBrc[b, , ] <- gm$NBrc; G$PPVrc[b, , ] <- gm$PPVrc; G$FLAGrc[b, , ] <- gm$FLAGrc
  if (b %% 200 == 0) cat(sprintf("  bootstrap %d / %d  (%.1f min)\n", b, B,
                                 as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
bm <- lapply(setNames(names(boot[[1]]), names(boot[[1]])),
             function(m) do.call(rbind, lapply(boot, `[[`, m)))   # each: B x 42
saveRDS(list(bm = bm, wf_ids = wf_ids, point = point), file.path(OUT_DIR, "bootstrap_draws.rds"))

q025 <- function(x) quantile(x, 0.025, na.rm = TRUE)
q975 <- function(x) quantile(x, 0.975, na.rm = TRUE)

## 8. (A) Each workflow against the best workflow for the metric ---------------
detail <- rbindlist(lapply(METRICS_A, function(m) {
  best <- which.max(pt[[m]])
  D <- bm[[m]] - bm[[m]][, best]
  dl <- if (m == "ROC") t(sapply(seq_along(wf_ids), function(j)
          if (j == best) c(diff = 0, se = 0, p = NA) else delong_paired(yv, P[, best], P[, j])))
        else matrix(NA, length(wf_ids), 3)
  data.table(metric = m, best_wf = wf_ids[best], wf_id = wf_ids,
             value = pt[[m]], diff_vs_best = pt[[m]] - pt[[m]][best],
             diff_lo = apply(D, 2, q025), diff_hi = apply(D, 2, q975),
             delong_p = dl[, 3], noninformative = noninf)
}))
detail[, indistinguishable := wf_id != best_wf & diff_lo <= 0 & diff_hi >= 0]
fwrite(detail, file.path(OUT_DIR, "T2_vs_best_detail.csv"))

T1 <- detail[wf_id != best_wf, .(
  best_wf = best_wf[1],
  best_value = point[[metric[1]]][match(best_wf[1], point$wf_id)],
  n_compared = .N,
  n_indistinguishable = sum(indistinguishable),
  n_indist_informative_only = sum(indistinguishable & !noninformative),
  n_informative = sum(!noninformative),
  n_delong_p_ge_005 = if (metric[1] == "ROC") sum(delong_p >= 0.05, na.rm = TRUE) else NA_integer_
), by = metric]
fwrite(T1, file.path(OUT_DIR, "T1_vs_best_summary.csv"))
print(T1)

## 9. (B) Rank stability -------------------------------------------------------
T3 <- rbindlist(lapply(METRICS_A, function(m) {
  Rk <- t(apply(-bm[[m]], 1, rank, ties.method = "average"))   # 1 = best
  data.table(metric = m, wf_id = wf_ids, point_value = pt[[m]],
             point_rank = rank(-pt[[m]], ties.method = "average"),
             rank_median = apply(Rk, 2, median),
             rank_lo = apply(Rk, 2, q025), rank_hi = apply(Rk, 2, q975),
             pct_rank1 = colMeans(Rk == 1) * 100,
             pct_top5 = colMeans(Rk <= 5) * 100)
}))
T3 <- merge(wf_info, T3, by = "wf_id", sort = FALSE)
fwrite(T3, file.path(OUT_DIR, "T3_rank_stability.csv"))
print(T3[, .(n_ever_rank1 = sum(pct_rank1 > 0), max_pct_rank1 = max(pct_rank1),
             wf_max = wf_id[which.max(pct_rank1)]), by = metric])

## 10. (C) Gain from recalibration within each workflow ------------------------
dIPA <- bm$IPA_rc - bm$IPA
T4 <- data.table(wf_id = wf_ids,
                 IPA = pt$IPA, IPA_lo = apply(bm$IPA, 2, q025), IPA_hi = apply(bm$IPA, 2, q975),
                 IPA_rc = pt$IPA_rc, IPA_rc_lo = apply(bm$IPA_rc, 2, q025),
                 IPA_rc_hi = apply(bm$IPA_rc, 2, q975),
                 dIPA = pt$IPA_rc - pt$IPA, dIPA_lo = apply(dIPA, 2, q025),
                 dIPA_hi = apply(dIPA, 2, q975), noninformative = noninf)
for (t in THS) {           # recalibrated NB minus the better default strategy
  ref <- max(0, NB_ALL[paste0("NBall", t * 100)])
  Dn  <- bm[[paste0("NBrc", t * 100)]] - ref
  T4[, paste0("NBrc", t * 100, "_vs_default") := pt[[paste0("NBrc", t * 100)]] - ref]
  T4[, paste0("NBrc", t * 100, "_vs_default_lo") := apply(Dn, 2, q025)]
  T4[, paste0("NBrc", t * 100, "_vs_default_hi") := apply(Dn, 2, q975)]
}
T4 <- merge(wf_info, T4, by = "wf_id", sort = FALSE)
fwrite(T4, file.path(OUT_DIR, "T4_recalibration_gain.csv"))
summ_C <- c(
  dIPA_CI_above_0   = sum(T4$dIPA_lo > 0),
  IPA_rc_point_gt_0 = sum(T4$IPA_rc > 0),
  IPA_rc_CI_above_0 = sum(T4$IPA_rc_lo > 0),
  sapply(THS, function(t) sum(T4[[paste0("NBrc", t * 100, "_vs_default_lo")]] > 0)) |>
    setNames(paste0("NBrc", THS * 100, "_CI_above_default")))
print(summ_C)
fwrite(data.table(item = names(summ_C), n_of_42 = summ_C),
       file.path(OUT_DIR, "T4_summary.csv"))

## 11. Figures -----------------------------------------------------------------
fam_cols <- c(glm = "#4C72B0", glmnet = "#55A868", lasso = "#8172B2", ridge = "#64B5CD",
              rf = "#C44E52", svm = "#DD8452", xgb = "#937860")
theme_set(theme_bw(base_size = 9) +
          theme(panel.grid.minor = element_blank(), legend.position = "bottom"))
save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 300)
  ggsave(file.path(OUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
}

# F1: rank intervals for the metrics that carry the argument
f1d <- T3[metric %in% c("ROC", "PR", "IPA_rc", "NBrc5")]
f1d[, metric := factor(metric, c("ROC", "PR", "IPA_rc", "NBrc5"),
                       c("ROC-AUC", "PR-AUC", "IPA (recalibrated)", "Net benefit, t = 5% (recalibrated)"))]
f1d[, wf_lab := factor(wf_id, rev(wf_ids))]
p1 <- ggplot(f1d, aes(y = wf_lab, colour = model)) +
  geom_errorbarh(aes(xmin = rank_lo, xmax = rank_hi), height = 0, linewidth = 0.5) +
  geom_point(aes(x = point_rank), size = 1.2) +
  facet_wrap(~ metric, nrow = 1) +
  scale_x_continuous("Rank among 42 workflows (1 = best); point = observed, bar = 95% bootstrap interval",
                     breaks = c(1, 10, 20, 30, 42)) +
  scale_colour_manual("Algorithm", values = fam_cols) + labs(y = NULL)
save_fig(p1, "F1_rank_intervals", 10, 7.5)

# F2: raw versus recalibrated IPA per workflow
f2d <- rbind(T4[, .(wf_id, model, version = "Uncalibrated", est = IPA, lo = IPA_lo, hi = IPA_hi)],
             T4[, .(wf_id, model, version = "Recalibrated", est = IPA_rc, lo = IPA_rc_lo, hi = IPA_rc_hi)])
f2d[, wf_lab := factor(wf_id, rev(wf_ids))]
f2d[, version := factor(version, c("Uncalibrated", "Recalibrated"))]
p2 <- ggplot(f2d, aes(y = wf_lab, x = est, xmin = lo, xmax = hi, colour = model)) +
  geom_vline(xintercept = 0, linetype = 2, colour = "grey40") +
  geom_pointrange(size = 0.15, linewidth = 0.4) +
  facet_wrap(~ version, scales = "free_x") +
  scale_colour_manual("Algorithm", values = fam_cols) +
  labs(x = "Index of prediction accuracy (95% bootstrap interval; 0 = null model)", y = NULL)
save_fig(p2, "F2_recalibration_gain", 8, 7.5)

# F3: recalibrated IPA across fold assignments
f3d <- melt(data.table(ipa_fs), measure.vars = wf_ids, variable.name = "wf_id", value.name = "IPA_rc")
f3d <- merge(f3d, wf_info, by = "wf_id")
f3d[, wf_lab := factor(wf_id, rev(wf_ids))]
p3 <- ggplot(f3d, aes(y = wf_lab, x = IPA_rc, fill = model)) +
  geom_vline(xintercept = 0, linetype = 2, colour = "grey40") +
  geom_boxplot(outlier.size = 0.3, linewidth = 0.25) +
  geom_point(data = merge(T5, wf_info, by = c("wf_id", "model", "recipe"))[, wf_lab := factor(wf_id, rev(wf_ids))],
             aes(x = IPA_rc_single, y = wf_lab), inherit.aes = FALSE, shape = 4, size = 1.2) +
  scale_fill_manual("Algorithm", values = fam_cols) +
  labs(x = sprintf("Recalibrated IPA over %d out-of-fold assignments (x = single assignment, seed 42)", N_FOLDSEED),
       y = NULL)
save_fig(p3, "F3_recal_fold_sensitivity", 8, 7.5)

## 12. (D) Full decision curves and PPV curves (recalibrated) -----------------
g0 <- grid_metrics(yv, P, Prc0)
NB_ALL_GRID <- (PREV - (1 - PREV) * THS_GRID / (1 - THS_GRID)) * 1000
T7 <- rbindlist(lapply(seq_along(wf_ids), function(j) data.table(
  wf_id = wf_ids[j], threshold = THS_GRID,
  NB_raw = g0$NBraw[, j],
  NB_rc = g0$NBrc[, j],
  NB_rc_lo = apply(G$NBrc[, , j], 2, q025), NB_rc_hi = apply(G$NBrc[, , j], 2, q975),
  NB_treat_all = NB_ALL_GRID, NB_default = pmax(0, NB_ALL_GRID),
  NBrc_minus_default_lo = apply(G$NBrc[, , j], 2, q025) - pmax(0, NB_ALL_GRID),
  PPV_raw = g0$PPVraw[, j], PPV_rc = g0$PPVrc[, j],
  PPV_rc_lo = apply(G$PPVrc[, , j], 2, q025), PPV_rc_hi = apply(G$PPVrc[, , j], 2, q975),
  pct_boot_ppv_defined = colMeans(!is.na(G$PPVrc[, , j])) * 100,
  flagged_pct_rc = g0$FLAGrc[, j],
  flagged_pct_rc_lo = apply(G$FLAGrc[, , j], 2, q025),
  flagged_pct_rc_hi = apply(G$FLAGrc[, , j], 2, q975))))
T7 <- merge(wf_info, T7, by = "wf_id", sort = FALSE)
T7[, NB_rc_exceeds_default_CI := NB_rc_lo > NB_default]
fwrite(T7, file.path(OUT_DIR, "T7_decision_curves.csv"))
T7s <- T7[, .(n_thresholds_CI_above_default = sum(NB_rc_exceeds_default_CI),
              thresholds_CI_above_default = paste(sprintf("%.1f%%", 100 * threshold[NB_rc_exceeds_default_CI]),
                                                  collapse = " ")), by = .(wf_id, model, recipe)]
fwrite(T7s, file.path(OUT_DIR, "T7_summary.csv"))

f4d <- copy(T7)[threshold <= 0.20]
f4d[, recipe := factor(recipe)]
p4 <- ggplot(f4d, aes(x = 100 * threshold)) +
  geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.3) +
  geom_line(aes(y = NB_treat_all), colour = "grey50", linetype = 2, linewidth = 0.3) +
  geom_ribbon(aes(ymin = NB_rc_lo, ymax = NB_rc_hi, fill = model), alpha = 0.25) +
  geom_line(aes(y = NB_rc, colour = model), linewidth = 0.5) +
  facet_grid(recipe ~ model) +
  coord_cartesian(ylim = c(-5, 12)) +
  scale_colour_manual("Algorithm", values = fam_cols, guide = "none") +
  scale_fill_manual("Algorithm", values = fam_cols, guide = "none") +
  labs(x = "Threshold probability (%)",
       y = "Net benefit per 1,000 patients (recalibrated; 95% bootstrap band)",
       caption = "Dashed: treat all. Horizontal line: treat none.")
save_fig(p4, "F4_dca_recalibrated", 11, 8)

f5d <- copy(T7)[threshold <= 0.20]
p5 <- ggplot(f5d, aes(x = 100 * threshold)) +
  geom_hline(yintercept = 100 * PREV, colour = "grey50", linetype = 2, linewidth = 0.3) +
  geom_ribbon(aes(ymin = 100 * PPV_rc_lo, ymax = 100 * PPV_rc_hi, fill = model), alpha = 0.25) +
  geom_line(aes(y = 100 * PPV_rc, colour = model), linewidth = 0.5) +
  facet_grid(recipe ~ model) +
  coord_cartesian(ylim = c(0, 40)) +
  scale_colour_manual("Algorithm", values = fam_cols, guide = "none") +
  scale_fill_manual("Algorithm", values = fam_cols, guide = "none") +
  labs(x = "Threshold probability (%)",
       y = "Positive predictive value among flagged patients (%; recalibrated)",
       caption = "Dashed: one-year mortality in the held-out set (1.04%). Lines end where no patient is flagged.")
save_fig(p5, "F5_ppv_recalibrated", 11, 8)

## 13. (E) Calibration-failure mechanism ----------------------------------------
# Intercept-only recalibration = logit(p') = a + logit(p): the correction that a
# pure prior (prevalence) shift requires. Full recalibration adds a slope.
# The share of the full IPA gain achieved by the intercept alone indicates
# whether the miscalibration is a global prior shift or something else.
cv_recal_intercept <- function(P, y, groups, k = K) {
  LP <- logit(P); out <- P
  ug <- unique(groups); yg <- y[match(ug, groups)]
  fa <- integer(length(ug))
  for (cl in 0:1) { w <- which(yg == cl); fa[w] <- sample(rep_len(sample(1:k), length(w))) }
  fold <- fa[match(groups, ug)]
  for (i in 1:k) {
    tr <- fold != i; te <- !tr
    a <- sapply(seq_len(ncol(P)), function(j)
      uniroot(function(a) sum(y[tr] - expit(a + LP[tr, j])), c(-40, 40))$root)
    out[te, ] <- expit(sweep(LP[te, , drop = FALSE], 2, a, `+`))
  }
  pmin(pmax(out, 1e-9), 1 - 1e-9)
}
citl_slope <- function(p, y) {
  lp <- logit(p)
  c(CITL = unname(coef(glm(y ~ 1, offset = lp, family = binomial()))[1]),
    slope = unname(coef(suppressWarnings(glm(y ~ lp, family = binomial())))[2]))
}
set.seed(SEED + 2)
ipa_int <- ipa_full <- matrix(NA_real_, N_DECOMP, ncol(P))
for (r in seq_len(N_DECOMP)) {
  st <- .Random.seed
  ipa_int[r, ]  <- ipa_vec(yv, cv_recal_intercept(P, yv, seq_len(n)))
  .Random.seed <<- st                         # same fold assignment for both
  ipa_full[r, ] <- ipa_vec(yv, cv_recal_grouped(P, yv, seq_len(n)))
}
cs <- t(sapply(seq_len(ncol(P)), function(j) citl_slope(P[, j], yv)))
raw <- d[, .(pct_pred_below_1e6 = mean(.pred_1 < 1e-6) * 100,
             pct_pred_below_0.001 = mean(.pred_1 < 0.001) * 100,
             mean_pred = mean(.pred_1), median_pred = median(.pred_1),
             median_pred_deaths = median(.pred_1[ev.ou2 == 1]),
             median_pred_survivors = median(.pred_1[ev.ou2 == 0]),
             n_unique_pred = uniqueN(.pred_1)), by = wf_id]
PREV_DEV    <- 36 / 3377                                   # development prevalence
THEORY_CITL <- -log((1/3) / (2/3) / (PREV_DEV / (1 - PREV_DEV)))  # = -3.837
T6 <- data.table(wf_id = wf_ids, CITL = cs[, "CITL"], slope = cs[, "slope"],
                 CITL_minus_theory = cs[, "CITL"] - THEORY_CITL,
                 IPA_raw = pt$IPA,
                 IPA_intercept_only = colMeans(ipa_int),
                 IPA_full = colMeans(ipa_full))
T6[, share_of_gain_by_intercept := fifelse(abs(IPA_full - IPA_raw) < 0.01, NA_real_,
                                           (IPA_intercept_only - IPA_raw) / (IPA_full - IPA_raw))]  # undefined when no gain
T6 <- merge(merge(wf_info, T6, by = "wf_id", sort = FALSE), raw, by = "wf_id", sort = FALSE)
# Patterns are assigned by algorithm family (and predictor scale for SVM) after
# inspection of CITL, slope and the distribution of predicted risk
# (Supplementary Table 9); constant predictors are identified first.
T6[, pattern := fcase(
  n_unique_pred == 1, "constant predictor",
  model %in% c("glmnet", "lasso", "ridge") | (model == "svm" & grepl("trans", recipe)),
    "global prior shift",
  model == "glm", "prior shift + overfitting",
  model == "rf", "local (partial) shift",
  model == "svm", "under-prediction",
  default = "other")]
fwrite(T6, file.path(OUT_DIR, "T6_calibration_mechanism.csv"))
cat(sprintf("Theoretical CITL under SMOTE (training event fraction 1/3, development prevalence %.4f): %.3f\n",
            PREV_DEV, THEORY_CITL))
print(T6[, .(n = .N, CITL_median = median(CITL), slope_median = median(slope, na.rm = TRUE),
             mean_pred_median = median(mean_pred),
             share_intercept_median = median(share_of_gain_by_intercept, na.rm = TRUE)),
         by = pattern])

writeLines(capture.output(sessionInfo()), file.path(OUT_DIR, "sessionInfo.txt"))
cat("Done. Outputs in", normalizePath(OUT_DIR), "\n")
