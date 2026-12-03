###############################################################################
# 20261201_reporting_set.R
#
# Additional performance outputs requested by the 2025 STRATOS guidance on
# performance measures (Van Calster et al., Lancet Digit Health 2025):
#   (A) predicted-risk distributions by outcome (data for Fig. 2A/B)
#   (B) calibration curves with bootstrap 95% CI bands (logistic and loess)
#   (D) bootstrap 95% CIs for calibration-in-the-large (CITL) and slope
#   (E) analytic prior correction: logit(p') = logit(p) + log(o / r), with
#       o = development-set event odds (36/3,341) and r = 0.5 (SMOTE ratio);
#       uses no validation-set outcome
#   (F) standardised net benefit (net benefit / prevalence)
#
# Input : all_test_pred.csv (exported validation-set predictions, 42 workflows)
# Output: reporting_out/
#
# The bootstrap replays the main analysis exactly (20261126_workflow_comparison_
# bootstrap.R, section 7): same seed, same resampling and the same out-of-fold
# recalibration calls in the same order, so every replicate is identical to the
# one behind the published intervals. This is checked against T8 at the end.
###############################################################################
suppressPackageStartupMessages(library(data.table))

IN_FILE <- "all_test_pred.csv"; OUT_DIR <- "reporting_out"
B <- 2000; K <- 10; SEED <- 42; N_FOLDSEED <- 200
THS <- c(0.01, 0.02, 0.03, 0.05)
REPS <- c("lasso_basic_3", "glm_basic_3", "rf_basic_2", "svm_basic_1")
dir.create(OUT_DIR, showWarnings = FALSE)

d <- fread(IN_FILE, encoding = "UTF-8")
setnames(d, names(d), sub("^﻿", "", names(d)))
wf_info <- unique(d[, .(wf_id, model, recipe)]); wf_ids <- wf_info$wf_id
P  <- as.matrix(dcast(d, row_test ~ wf_id, value.var = ".pred_1")[, ..wf_ids])
yv <- unique(d[, .(row_test, ev.ou2)])[order(row_test)]$ev.ou2
stopifnot(nrow(P) == 1448, sum(yv) == 15, ncol(P) == 42)
P <- pmin(pmax(P, 1e-9), 1 - 1e-9)
n <- length(yv); PREV <- mean(yv); BRIER_NULL <- PREV * (1 - PREV)

logit <- function(p) log(p / (1 - p)); expit <- function(x) 1 / (1 + exp(-x))
ipa_vec <- function(y, P) 1 - colMeans((P - y)^2) / BRIER_NULL
nb_vec  <- function(y, P, t) {
  f <- P >= t
  (colSums(f & y == 1) - colSums(f & y == 0) * t / (1 - t)) / length(y) * 1000
}
# --- identical to the main script ---------------------------------------------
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
cv_recal_grouped <- function(P, y, groups, k = K) {
  LP <- logit(P); out <- P
  ug <- unique(groups); yg <- y[match(ug, groups)]
  fa <- integer(length(ug))
  for (cl in 0:1) { w <- which(yg == cl); fa[w] <- sample(rep_len(sample(1:k), length(w))) }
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
# --- new: batched CITL (intercept with logit(p) as offset) --------------------
citl_vec <- function(LP, y, iters = 50) {
  a <- rep(0, ncol(LP))
  for (it in seq_len(iters)) {
    mu <- expit(pmin(pmax(LP + rep(a, each = nrow(LP)), -30), 30))
    da <- colSums(y - mu) / pmax(colSums(mu * (1 - mu)), 1e-12)
    da <- pmax(pmin(da, 5), -5); a <- a + da
    if (max(abs(da)) < 1e-10) break
  }
  a
}
slope_vec <- function(LP, y) fit2(LP, y, iters = 60, ridge = 0)$b

PREV_DEV <- 36 / 3377
SHIFT <- log((PREV_DEV / (1 - PREV_DEV)) / 0.5)          # = -3.837
Ppc <- pmin(pmax(expit(logit(P) + SHIFT), 1e-9), 1 - 1e-9)
cat(sprintf("Prior-correction shift log(o/r) = %.3f\n", SHIFT))

## Point estimates -------------------------------------------------------------
LP <- logit(P)
pt <- data.table(wf_id = wf_ids,
  CITL = citl_vec(LP, yv), slope = slope_vec(LP, yv),
  IPA = ipa_vec(yv, P), IPA_pc = ipa_vec(yv, Ppc),
  CITL_pc = citl_vec(logit(Ppc), yv),
  mean_pred = colMeans(P), mean_pred_pc = colMeans(Ppc),
  OE = sum(yv) / colSums(P), OE_pc = sum(yv) / colSums(Ppc))
for (t in THS) pt[[paste0("NBpc", t * 100)]] <- nb_vec(yv, Ppc, t)

## Averaged out-of-fold recalibration (as in the main script, section 6) ------
set.seed(SEED); invisible(cv_recal_grouped(P, yv, seq_len(n)))   # keep RNG in step
set.seed(SEED + 1)
Prc_sum <- 0 * P
for (r in seq_len(N_FOLDSEED)) Prc_sum <- Prc_sum + cv_recal_grouped(P, yv, seq_len(n))
Prc_avg <- Prc_sum / N_FOLDSEED
pt$IPA_rc_avg <- ipa_vec(yv, Prc_avg)

## Bootstrap (replays section 7 of the main script) ----------------------------
idx1 <- which(yv == 1); idx0 <- which(yv == 0)
GRID <- seq(log(1e-4), log(0.5), length.out = 120)          # log-risk grid for curves
jr <- match(REPS, wf_ids)
store <- list(); cur <- list(); lo_cur <- list()
set.seed(SEED)
t0 <- Sys.time()
for (b in seq_len(B)) {
  s  <- c(sample(idx1, length(idx1), TRUE), sample(idx0, length(idx0), TRUE))
  ys <- yv[s]; Ps <- P[s, , drop = FALSE]
  Prc <- cv_recal_grouped(Ps, ys, groups = s)
  LPs <- logit(Ps); Ppcs <- Ppc[s, , drop = FALSE]
  store[[b]] <- list(IPA_rc = ipa_vec(ys, Prc), CITL = citl_vec(LPs, ys),
                     slope = slope_vec(LPs, ys), IPA_pc = ipa_vec(ys, Ppcs),
                     CITL_pc = citl_vec(logit(Ppcs), ys),
                     NBpc1 = nb_vec(ys, Ppcs, .01), NBpc2 = nb_vec(ys, Ppcs, .02),
                     NBpc3 = nb_vec(ys, Ppcs, .03), NBpc5 = nb_vec(ys, Ppcs, .05))
  # calibration curves for the four representative workflows
  cc <- list()
  for (j in jr) for (st in c("raw", "rc")) {
    q <- if (st == "raw") Ps[, j] else Prc[, j]
    lq <- logit(q)
    f <- fit2(matrix(lq), ys, iters = 60, ridge = 0)
    xg <- logit(exp(GRID))
    lg <- expit(f$a + f$b * xg)
    lo <- tryCatch({
      m <- loess(ys ~ lq, span = 0.75, degree = 2, family = "gaussian")
      pmin(pmax(predict(m, newdata = data.frame(lq = xg)), 0), 1)
    }, error = function(e) rep(NA_real_, length(GRID)))
    cc[[paste(wf_ids[j], st, "logistic")]] <- lg
    cc[[paste(wf_ids[j], st, "loess")]] <- lo
  }
  cur[[b]] <- cc
  if (b %% 250 == 0) cat(sprintf("  bootstrap %d / %d (%.1f min)\n", b, B,
                                 as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
bm <- lapply(setNames(names(store[[1]]), names(store[[1]])),
             function(m) do.call(rbind, lapply(store, `[[`, m)))
q <- function(x, p) apply(x, 2, quantile, p, na.rm = TRUE)
ci <- data.table(wf_id = wf_ids)
for (m in names(bm)) { ci[[paste0("lo_", m)]] <- q(bm[[m]], .025); ci[[paste0("hi_", m)]] <- q(bm[[m]], .975) }
NBALL <- sapply(THS, function(t) (PREV - (1 - PREV) * t / (1 - t)) * 1000)
for (k in seq_along(THS)) {
  nm <- paste0("NBpc", THS[k] * 100)
  ci[[paste0(nm, "_vs_default_lo")]] <- q(bm[[nm]] - max(0, NBALL[k]), .025)
}
res <- merge(merge(wf_info, pt, by = "wf_id", sort = FALSE), ci, by = "wf_id", sort = FALSE)
fwrite(res, file.path(OUT_DIR, "R1_calibration_prior_correction.csv"))

## Check: replicates identical to the main analysis ------------------------------
T8 <- fread("wf_comparison_out/T8_wf42_canonical.csv")
chk <- merge(res[, .(wf_id, lo_IPA_rc, hi_IPA_rc)], T8[, .(wf_id, lo_T8 = lo_IPA_rc, hi_T8 = hi_IPA_rc)], by = "wf_id")
cat(sprintf("Max |difference| from T8 bootstrap limits of recalibrated IPA: %.2e\n",
            max(abs(chk$lo_IPA_rc - chk$lo_T8), abs(chk$hi_IPA_rc - chk$hi_T8))))

## Calibration curves: point estimate and band ---------------------------------
curves <- rbindlist(lapply(names(cur[[1]]), function(key) {
  M <- do.call(rbind, lapply(cur, `[[`, key))
  sp <- strsplit(key, " ")[[1]]
  data.table(wf_id = sp[1], state = sp[2], method = sp[3], risk = exp(GRID),
             lo = apply(M, 2, quantile, .025, na.rm = TRUE),
             hi = apply(M, 2, quantile, .975, na.rm = TRUE))
}))
pc <- rbindlist(lapply(jr, function(j) rbindlist(lapply(c("raw", "rc"), function(st) {
  qv <- if (st == "raw") P[, j] else Prc_avg[, j]; lq <- logit(qv); xg <- logit(exp(GRID))
  f <- fit2(matrix(lq), yv, iters = 60, ridge = 0)
  m <- loess(yv ~ lq, span = 0.75, degree = 2, family = "gaussian")
  rng <- quantile(qv, c(.025, .975))
  rbind(data.table(wf_id = wf_ids[j], state = st, method = "logistic", risk = exp(GRID),
                   est = expit(f$a + f$b * xg), lo_q = rng[1], hi_q = rng[2]),
        data.table(wf_id = wf_ids[j], state = st, method = "loess", risk = exp(GRID),
                   est = pmin(pmax(predict(m, newdata = data.frame(lq = xg)), 0), 1),
                   lo_q = rng[1], hi_q = rng[2]))
}))))
curves <- merge(pc, curves, by = c("wf_id", "state", "method", "risk"))
fwrite(curves, file.path(OUT_DIR, "R2_calibration_curves.csv"))

## Predicted risks of the representative workflows (for Fig. 2A/B) -------------
dist <- rbindlist(lapply(jr, function(j) data.table(wf_id = wf_ids[j], row_test = seq_len(n),
  death = yv, raw = P[, j], recal = Prc_avg[, j], prior = Ppc[, j])))
fwrite(dist, file.path(OUT_DIR, "R3_risk_by_outcome.csv"))
writeLines(capture.output(sessionInfo()), file.path(OUT_DIR, "sessionInfo.txt"))
cat("done\n")
