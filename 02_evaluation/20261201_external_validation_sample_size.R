###############################################################################
# 20261201_external_validation_sample_size.R
#
# Minimum sample size for a future external validation (Riley et al., Stat Med
# 2021;40:4230-51), following the authors' worked example for a rare outcome:
# target 95% CI widths of 1.0 for O/E, 0.2 for the calibration slope, 0.1 for the
# C statistic and 0.2 for standardised net benefit (sNB).
#   - O/E and C statistic: pmvalsampsize (normal linear predictor, as the package
#     requires); these two criteria do not depend on the shape of the distribution.
#   - Calibration slope (Riley eq. 7) and sNB (eq. 13): computed from the OBSERVED
#     linear predictor values, as the authors recommend when validation data exist.
# Linear predictor: recalibrated lasso, 3-month window, original scale
# (reporting_out/R3_risk_by_outcome.csv from 20261201_reporting_set.R).
###############################################################################
suppressPackageStartupMessages({ library(data.table); library(pmvalsampsize) })
OUT_DIR <- "reporting_out"
d  <- fread(file.path(OUT_DIR, "R3_risk_by_outcome.csv"))[wf_id == "lasso_basic_3"]
p  <- pmin(pmax(d$recal, 1e-9), 1 - 1e-9); lp <- log(p / (1 - p))
phi <- 15 / 1448
cat(sprintf("Observed LP: mean %.3f, SD %.3f; mean predicted risk %.4f\n", mean(lp), sd(lp), mean(p)))

# O/E and C statistic (pmvalsampsize)
pm <- function(cs) pmvalsampsize(type = "b", prevalence = phi, cstatistic = cs,
                                 lpnorm = c(mean(lp), sd(lp)), oeciwidth = 1.0,
                                 csciwidth = 0.2, cstatciwidth = 0.1, seed = 1234)$results_table
r80 <- pm(0.80); r75 <- pm(0.75)

# Calibration slope (eq. 7) with alpha = 0, beta = 1 on the observed LP
se_b <- 0.051
w   <- p * (1 - p)
Ia  <- mean(w); Iab <- mean(lp * w); Ib <- mean(lp^2 * w)
n_slope <- ceiling(Ia / (se_b^2 * (Ia * Ib - Iab^2)))

# Standardised net benefit (eq. 13), sensitivity and specificity implied by a
# well-calibrated model with the observed predicted risks (analytic, no simulation)
snb_n <- function(t, se = 0.051) {
  pos  <- p >= t
  sens <- sum(p[pos]) / sum(p); spec <- sum((1 - p)[!pos]) / sum(1 - p)
  ph   <- mean(p); wt <- (1 - ph) / ph * t / (1 - t)
  n <- (sens * (1 - sens) / ph + wt^2 * spec * (1 - spec) / (1 - ph) +
        wt^2 * (1 - spec)^2 / (ph * (1 - ph))) / se^2
  c(threshold = t, sensitivity = sens, specificity = spec,
    sNB = sens - (1 - spec) * wt, n = ceiling(n))
}
nb <- t(sapply(c(0.01, 0.02, 0.05), snb_n))

res <- data.table(criterion = c("O/E (CI width 1.0)", "Calibration slope (CI width 0.2), observed LP",
                                "C statistic 0.80 (CI width 0.1)", "C statistic 0.75 (CI width 0.1)",
                                sprintf("sNB at %.0f%% (CI width 0.2)", nb[, "threshold"] * 100),
                                "Calibration slope, normal LP (pmvalsampsize)"),
                  n = c(r80[1, 1], n_slope, r80[3, 1], r75[3, 1], nb[, "n"], r80[2, 1]))
res[, deaths := round(n * phi)]
print(res); print(round(nb, 3))
fwrite(res, file.path(OUT_DIR, "R4_external_validation_sample_size.csv"))
