###############################################################
# Release note (added for public release; not part of the original run)
# This is the model-development script as run on the closed analysis server
# of the Korean National Health Insurance Service (NHIS), version of
# 2026-01-31. For release, comments were translated into English and two
# server paths were redacted (the output directory assignment, out_dir, and
# one commented-out path); no other code was changed.
# Individual-level NHIS data cannot be shared, so the script cannot be run
# outside the NHIS environment. See README.md for the outputs used in the
# article and for known issues.
###############################################################

###############################################################
# AOSD 1-year Mortality – ML Pipeline 
###############################################################

###############################################################
# 0. Packages & global options
###############################################################
library(tidymodels)
library(themis)      # step_smote
library(vip)
library(doFuture)
library(future)
library(fastshap)
library(dplyr)
library(ggplot2)
library(tidyr)
library(readr)
library(stringr)
library(ResourceSelection)
library(broom)
library(sessioninfo)
library(purrr)
library(workflows)
library(parsnip)
library(rmda)
library(openxlsx)

tidymodels_prefer()
options(yardstick.event_level = "second")
theme_set(theme_minimal())

suffix_tag <- "20260106"
out_dir <- "data_out/"  # server path redacted for release
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

###############################################################
# 1. Data load & variable setup
###############################################################
df <- readr::read_csv("aosd_df_cl_20250929.csv")

df <- df %>%
  mutate_at(
    vars(sex, smk, dsb, nhis1, AIDS, CBVD, CHF, COPD, DEM, DMNC, DMYC,
         KD, LDMD, LDMS, MI, PARA, PUD, PVD, MAS, dc, ev.ou2, cluster),
    as.factor
  )

# Prevent target leakage: exclude dur (follow-up duration) and dc (claims-based disease-course class)
df <- df %>%
  dplyr::select(
    age.n, bmi.n, CCI_score, dur, out.n, bed.n, dc,
    dsb, smk, nhis1,
    PUD, COPD, LDMD, DMNC, PVD, CBVD, CHF, DEM, DMYC, PARA,
    MI, KD, LDMS, AIDS, MAS, cluster, sex,
    cs_mo1, b_mo1, is_mo1, steroid_mo1, nsaids_mo1,
    cs_mo3, b_mo3, is_mo3, steroid_mo3, nsaids_mo3,
    ev.ou2
  ) %>%
  dplyr::select(-dur, -dc)

ratio_vars_1m  <- c("cs_mo1", "b_mo1", "is_mo1", "steroid_mo1", "nsaids_mo1")
ratio_vars_3m  <- c("cs_mo3", "b_mo3", "is_mo3", "steroid_mo3", "nsaids_mo3")
ratio_vars_all <- c(ratio_vars_1m, ratio_vars_3m)

cat_vars <- c("dsb","smk","nhis1")
num_vars_for_trans <- c("bmi.n","CCI_score","out.n","bed.n")
num_vars_base <- c("age.n")

raw_data <- df %>%
  dplyr::mutate(.id = dplyr::row_number())

###############################################################
# 2. Train/Test split & repeated CV folds
###############################################################
set.seed(42)
data_split <- initial_split(raw_data, prop = 0.7, strata = ev.ou2)
train_data <- training(data_split)
test_data  <- testing(data_split)

test_data <- test_data %>% mutate(row_test = row_number())

set.seed(42)
data_folds <- vfold_cv(train_data, v = 5, repeats = 5, strata = ev.ou2)

pos_level <- levels(train_data$ev.ou2)[2]
neg_level <- levels(train_data$ev.ou2)[1]
prob_col  <- paste0(".pred_", pos_level)

###############################################################
# 3. Recipes: basic_1~3, trans_1~3 (+ imputation)
###############################################################
base_recipe <- function(data) {
  recipe(ev.ou2 ~ ., data = data) %>%
    update_role(.id, new_role = "ID")
}

rec_basic_1 <- base_recipe(train_data) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

rec_basic_2 <- base_recipe(train_data) %>%
  step_rm(all_of(ratio_vars_3m)) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

rec_basic_3 <- base_recipe(train_data) %>%
  step_rm(all_of(ratio_vars_1m)) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

rec_trans_1 <- base_recipe(train_data) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_logit(all_of(ratio_vars_all), offset = 0.001) %>%
  step_YeoJohnson(all_of(num_vars_for_trans)) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

rec_trans_2 <- base_recipe(train_data) %>%
  step_rm(all_of(ratio_vars_3m)) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_logit(all_of(ratio_vars_1m), offset = 0.001) %>%
  step_YeoJohnson(all_of(num_vars_for_trans)) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

rec_trans_3 <- base_recipe(train_data) %>%
  step_rm(all_of(ratio_vars_1m)) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
  step_logit(all_of(ratio_vars_3m), offset = 0.001) %>%
  step_YeoJohnson(all_of(num_vars_for_trans)) %>%
  step_smote(ev.ou2, over_ratio = 0.5) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

recipe_list <- list(
  basic_1 = rec_basic_1,
  basic_2 = rec_basic_2,
  basic_3 = rec_basic_3,
  trans_1 = rec_trans_1,
  trans_2 = rec_trans_2,
  trans_3 = rec_trans_3
)

###############################################################
# 4. Model specifications
###############################################################
glm_spec <- logistic_reg(mode = "classification") %>% set_engine("glm")

glmnet_spec <- logistic_reg(
  mode    = "classification",
  penalty = tune(),
  mixture = tune()
) %>% set_engine("glmnet")

lasso_spec <- logistic_reg(
  mode    = "classification",
  penalty = tune(),
  mixture = 1
) %>% set_engine("glmnet")

ridge_spec <- logistic_reg(
  mode    = "classification",
  penalty = tune(),
  mixture = 0
) %>% set_engine("glmnet")

rf_spec <- rand_forest(
  mode  = "classification",
  mtry  = tune(),
  min_n = tune(),
  trees = 1000
) %>% set_engine("ranger", importance = "impurity")

xgb_spec <- boost_tree(
  mode           = "classification",
  trees          = 1000,
  tree_depth     = tune(),
  learn_rate     = tune(),
  loss_reduction = tune(),
  min_n          = tune(),
  sample_size    = tune(),
  stop_iter      = 20
) %>% set_engine("xgboost")

svm_spec <- svm_rbf(
  mode      = "classification",
  cost      = tune(),
  rbf_sigma = tune()
) %>% set_engine("kernlab")

model_specs <- list(
  glm    = glm_spec,
  glmnet = glmnet_spec,
  lasso  = lasso_spec,
  ridge  = ridge_spec,
  rf     = rf_spec,
  xgb    = xgb_spec,
  svm    = svm_spec
)

###############################################################
# 5. Metrics, control & grids
###############################################################
metrics <- metric_set(
  pr_auc,
  roc_auc,
  accuracy,
  sens,
  spec,
  precision,
  f_meas,
  brier_class,
  mn_log_loss
)

ctrl <- control_grid(
  save_pred     = TRUE,
  save_workflow = TRUE,
  allow_par     = TRUE
)

glmnet_params <- parameters(glmnet_spec)
glmnet_grid <- grid_regular(glmnet_params, levels = c(penalty = 30, mixture = 5))

lambda_grid <- tibble(penalty = 10^seq(-4, 1, length.out = 40))

rf_params <- parameters(rf_spec) %>%
  update(
    mtry  = mtry(range = c(2L, min(25L, ncol(train_data) - 1L))),
    min_n = min_n(range = c(10L, 80L))
  )
rf_grid <- grid_regular(rf_params, levels = 5)

xgb_params <- parameters(xgb_spec) %>%
  update(
    tree_depth     = tree_depth(range = c(2L, 4L)),
    min_n          = min_n(range = c(20L, 80L)),
    learn_rate     = learn_rate(range = c(0.02, 0.15)),
    loss_reduction = loss_reduction(range = c(0, 5)),
    sample_size    = sample_prop(range = c(0.5, 0.9))
  )
xgb_grid <- grid_latin_hypercube(xgb_params, size = 30)

svm_params <- parameters(svm_spec)
svm_grid <- grid_regular(svm_params, levels = 5)

grid_list <- list(
  glm    = NULL,
  glmnet = glmnet_grid,
  lasso  = lambda_grid,
  ridge  = lambda_grid,
  rf     = rf_grid,
  xgb    = xgb_grid,
  svm    = svm_grid
)

###############################################################
# 6. CV across all model × recipe combos (with RDS cache)
###############################################################
cv_rds_file <- file.path(out_dir, paste0("cv_resamples_all_", suffix_tag, ".rds"))

if (file.exists(cv_rds_file)) {
  message("Loading CV tuning results from RDS: ", cv_rds_file)
  cv_obj <- readRDS(cv_rds_file)
  resamples_list  <- cv_obj$resamples_list
  cv_summary_all  <- cv_obj$cv_summary_all
  cv_timing       <- cv_obj$cv_timing
} else {
  message("Running CV tuning for all model × recipe combos ...")
  
  resamples_list   <- list()
  cv_summary_list  <- list()
  cv_timing_list   <- list()
  
  for (rec_name in names(recipe_list)) {
    rec_obj <- recipe_list[[rec_name]]
    
    for (mod_name in names(model_specs)) {
      wf <- workflow() %>%
        add_model(model_specs[[mod_name]]) %>%
        add_recipe(rec_obj)
      
      wf_id <- paste(mod_name, rec_name, sep = "_")
      message("  -> CV start: ", wf_id)
      
      t_start <- Sys.time()
      
      set.seed(42)
      if (mod_name == "glm") {
        res <- fit_resamples(
          wf,
          resamples = data_folds,
          metrics   = metrics,
          control   = ctrl
        )
      } else {
        res <- tune_grid(
          wf,
          resamples = data_folds,
          grid      = grid_list[[mod_name]],
          metrics   = metrics,
          control   = ctrl
        )
      }
      
      t_end <- Sys.time()
      elapsed_sec <- as.numeric(difftime(t_end, t_start, units = "secs"))
      elapsed_min <- as.numeric(difftime(t_end, t_start, units = "mins"))
      
      message("  -> CV done: ", wf_id, " (", round(elapsed_min, 1), " min)")
      
      resamples_list[[wf_id]] <- res
      
      cv_summary_list[[wf_id]] <- collect_metrics(res) %>%
        mutate(model = mod_name, recipe = rec_name, wf_id = wf_id)
      
      cv_timing_list[[wf_id]] <- tibble(
        wf_id       = wf_id,
        model       = mod_name,
        recipe      = rec_name,
        elapsed_sec = elapsed_sec,
        elapsed_min = elapsed_min,
        start_time  = t_start,
        end_time    = t_end
      )
    }
  }
  
  cv_summary_all <- bind_rows(cv_summary_list)
  cv_timing      <- bind_rows(cv_timing_list)
  
  write_csv(cv_timing, file.path(out_dir, paste0("cv_timing_", suffix_tag, ".csv")))
  
  saveRDS(
    list(
      resamples_list = resamples_list,
      cv_summary_all = cv_summary_all,
      cv_timing      = cv_timing
    ),
    file = cv_rds_file
  )
}

cv_pr_auc_all <- cv_summary_all %>%
  filter(.metric == "pr_auc") %>%
  arrange(desc(mean))

write_csv(cv_pr_auc_all, file.path(out_dir, paste0("cv_pr_auc_table_", suffix_tag, ".csv")))

p_cv_pr <- cv_pr_auc_all %>%
  ggplot(aes(x = model, y = mean, fill = recipe)) +
  geom_col(position = "dodge") +
  labs(x = "Model", y = "CV PR_AUC (mean)", fill = "Recipe",
       title = "CV PR_AUC: basic_1~3 vs trans_1~3") +
  theme_minimal()

ggsave(file.path(out_dir, paste0("cv_pr_auc_", suffix_tag, ".png")),
       p_cv_pr, width = 7, height = 5, dpi = 300)

###############################################################
# 7. Test-set evaluation (all model × recipe)
###############################################################
test_metrics_list <- list()
test_pred_list    <- list()
wf_final_list     <- list()
best_param_list   <- list()

for (rec_name in names(recipe_list)) {
  rec_obj <- recipe_list[[rec_name]]
  
  for (mod_name in names(model_specs)) {
    wf_base <- workflow() %>%
      add_model(model_specs[[mod_name]]) %>%
      add_recipe(rec_obj)
    
    wf_id  <- paste(mod_name, rec_name, sep = "_")
    res_cv <- resamples_list[[wf_id]]
    
    set.seed(42)
    if (mod_name == "glm") {
      best_param <- tibble()
      final_wf   <- wf_base
    } else {
      best_param <- select_best(res_cv, "pr_auc")
      final_wf   <- finalize_workflow(wf_base, best_param)
    }
    
    final_fit <- final_wf %>%
      last_fit(split = data_split, metrics = metrics)
    
    test_metrics_list[[wf_id]] <- collect_metrics(final_fit) %>%
      mutate(model = mod_name, recipe = rec_name, wf_id = wf_id)
    
    # collect_predictions() contains truth and probability cols (.pred_{level})
    test_pred_list[[wf_id]] <- collect_predictions(final_fit) %>%
      mutate(model = mod_name, recipe = rec_name, wf_id = wf_id) %>%
      left_join(test_data %>% select(.id, row_test), by = ".id")  # keep row_test consistent
    
    wf_final_list[[wf_id]] <- final_wf
    
    if (nrow(best_param) > 0) {
      best_param_list[[wf_id]] <- best_param %>%
        mutate(model = mod_name, recipe = rec_name, wf_id = wf_id)
    } else {
      best_param_list[[wf_id]] <- tibble(model = mod_name, recipe = rec_name, wf_id = wf_id)
    }
  }
}

test_metrics_all <- bind_rows(test_metrics_list)
all_test_pred    <- bind_rows(test_pred_list)
wf_list          <- wf_final_list

hyperparam_all <- best_param_list %>%
  purrr::discard(~ nrow(.x) == 0L) %>%
  bind_rows()

# SAVE test metrics
write_csv(test_metrics_all, file.path(out_dir, paste0("test_metrics_all_", suffix_tag, ".csv")))
write_csv(all_test_pred,    file.path(out_dir, paste0("test_predictions_all_", suffix_tag, ".csv")))
write_csv(hyperparam_all,   file.path(out_dir, paste0("hyperparameters_all_", suffix_tag, ".csv")))

# Create wide metrics table (FIX: was missing)
test_metrics_wide <- test_metrics_all %>%
  select(model, recipe, wf_id, .metric, .estimate) %>%
  pivot_wider(names_from = .metric, values_from = .estimate)

write_csv(test_metrics_wide, file.path(out_dir, paste0("test_metrics_wide_", suffix_tag, ".csv")))

# Plot PR_AUC & ROC_AUC on test
p_test_perf <- test_metrics_all %>%
  filter(.metric %in% c("pr_auc","roc_auc")) %>%
  ggplot(aes(x = model, y = .estimate, fill = recipe)) +
  geom_col(position = "dodge") +
  facet_wrap(~ .metric, scales = "free_y") +
  coord_flip() +
  labs(x = "Model", y = "Estimate", fill = "Recipe",
       title = "Test-set Performance (PR_AUC & ROC_AUC)") +
  theme_minimal()

ggsave(file.path(out_dir, paste0("test_perf_prroc_", suffix_tag, ".png")),
       p_test_perf, width = 7, height = 5, dpi = 300)

###############################################################
# 8. Candidate model selection (based on test metrics)
###############################################################
pr_auc_threshold   <- 0.95
sens_min_candidate <- 0.95
spec_min_candidate <- 0.30

candidates_raw <- test_metrics_wide %>%
  filter(pr_auc >= pr_auc_threshold)

if (nrow(candidates_raw) == 0L) {
  message("No model achieved PR_AUC ≥ ", pr_auc_threshold, ". Falling back to all models.")
  candidates_raw <- test_metrics_wide
}

candidate_set <- candidates_raw %>%
  filter(sens >= sens_min_candidate, spec >= spec_min_candidate)

if (nrow(candidate_set) == 0L) {
  message("No model met sens/spec constraints after PR_AUC filtering. Using PR_AUC-filtered set only.")
  candidate_set <- candidates_raw
}

candidate_ranked <- candidate_set %>%
  arrange(desc(sens), desc(roc_auc), desc(spec), desc(pr_auc))

candidate_all <- candidate_ranked

write_csv(candidate_all, file.path(out_dir, paste0("candidate_models_all_", suffix_tag, ".csv")))

###############################################################
# 9. Threshold-wise performance & subgroup (ALL candidates)
###############################################################
thresholds <- seq(0.05, 0.5, by = 0.05)
thr_metric_set <- metric_set(accuracy, sens, spec, precision, recall, f_meas)

threshold_perf_all <- purrr::pmap_dfr(
  .l = list(candidate_all$model, candidate_all$recipe),
  .f = function(m, r) {
    
    df_pred <- all_test_pred %>%
      filter(model == m, recipe == r) %>%
      mutate(prob = .data[[prob_col]]) %>%
      left_join(test_data %>% select(row_test, age.n, sex, nhis1), by = "row_test")
    
    purrr::map_dfr(
      thresholds,
      function(th) {
        
        df_th <- df_pred %>%
          mutate(
            .pred_class_thr = factor(
              ifelse(prob >= th, pos_level, neg_level),
              levels = levels(train_data$ev.ou2)
            )
          )
        
        m_tbl <- thr_metric_set(df_th, truth = ev.ou2, estimate = .pred_class_thr)
        
        tp <- sum(df_th$ev.ou2 == pos_level & df_th$.pred_class_thr == pos_level, na.rm = TRUE)
        fp <- sum(df_th$ev.ou2 == neg_level & df_th$.pred_class_thr == pos_level, na.rm = TRUE)
        tn <- sum(df_th$ev.ou2 == neg_level & df_th$.pred_class_thr == neg_level, na.rm = TRUE)
        fn <- sum(df_th$ev.ou2 == pos_level & df_th$.pred_class_thr == neg_level, na.rm = TRUE)
        
        m_tbl %>%
          mutate(model = m, recipe = r, threshold = th,
                 TP = tp, FP = fp, TN = tn, FN = fn)
      }
    )
  }
)

threshold_perf_wide_all <- threshold_perf_all %>%
  select(model, recipe, threshold, .metric, .estimate, TP, FP, TN, FN) %>%
  pivot_wider(names_from = .metric, values_from = .estimate) %>%
  arrange(model, recipe, threshold)

write_csv(threshold_perf_wide_all,
          file.path(out_dir, paste0("threshold_perf_all_candidates_", suffix_tag, ".csv")))

# threshold-wise plots
for (i in seq_len(nrow(candidate_all))) {
  m_i <- candidate_all$model[i]
  r_i <- candidate_all$recipe[i]
  
  df_i <- threshold_perf_all %>%
    filter(model == m_i, recipe == r_i,
           .metric %in% c("sens", "spec", "precision", "f_meas"))
  
  p_thr_i <- ggplot(df_i, aes(x = threshold, y = .estimate, color = .metric)) +
    geom_line() +
    geom_point() +
    scale_x_continuous(breaks = thresholds) +
    labs(
      x = "Classification threshold",
      y = "Estimate",
      color = "Metric",
      title = paste0("Threshold-wise performance – ", m_i, ", recipe = ", r_i)
    ) +
    theme_minimal()
  
  ggsave(file.path(out_dir, paste0("threshold_perf_", m_i, "_", r_i, "_", suffix_tag, ".png")),
         p_thr_i, width = 7, height = 5, dpi = 300)
}

# subgroup perf (fixed threshold)
subgroup_thr <- 0.01

subgroup_perf_all <- purrr::pmap_dfr(
  .l = list(candidate_all$model, candidate_all$recipe),
  .f = function(m, r) {
    
    df_pred <- all_test_pred %>%
      filter(model == m, recipe == r) %>%
      mutate(prob = .data[[prob_col]]) %>%
      left_join(test_data %>% select(row_test, age.n, sex, nhis1), by = "row_test") %>%
      mutate(
        age_group = case_when(age.n < 50 ~ "<50", TRUE ~ "≥50"),
        .pred_class_thr = factor(
          ifelse(prob >= subgroup_thr, pos_level, neg_level),
          levels = levels(train_data$ev.ou2)
        )
      )
    
    age_tbl <- df_pred %>%
      group_by(age_group) %>%
      thr_metric_set(truth = ev.ou2, estimate = .pred_class_thr) %>%
      ungroup() %>%
      mutate(model = m, recipe = r, subgroup = "age_group", level = as.character(age_group)) %>%
      select(model, recipe, subgroup, level, .metric, .estimate)
    
    sex_tbl <- df_pred %>%
      group_by(sex) %>%
      thr_metric_set(truth = ev.ou2, estimate = .pred_class_thr) %>%
      ungroup() %>%
      mutate(model = m, recipe = r, subgroup = "sex", level = as.character(sex)) %>%
      select(model, recipe, subgroup, level, .metric, .estimate)
    
    nhis_tbl <- df_pred %>%
      group_by(nhis1) %>%
      thr_metric_set(truth = ev.ou2, estimate = .pred_class_thr) %>%
      ungroup() %>%
      mutate(model = m, recipe = r, subgroup = "nhis1", level = as.character(nhis1)) %>%
      select(model, recipe, subgroup, level, .metric, .estimate)
    
    bind_rows(age_tbl, sex_tbl, nhis_tbl)
  }
)

write_csv(subgroup_perf_all,
          file.path(out_dir, paste0("subgroup_perf_all_candidates_", suffix_tag, ".csv")))

###############################################################
# 10. Calibration (Brier, CITL, slope, HL + plots)
###############################################################
calc_calib_stats_one <- function(df_pred, model_name, recipe_name, g_hl = 10, eps = 1e-6) {
  
  df_cal <- df_pred %>%
    mutate(
      prob  = .data[[prob_col]],
      event = as.numeric(ev.ou2 == pos_level)
    )
  
  brier_val <- mean((df_cal$event - df_cal$prob)^2, na.rm = TRUE)
  
  df_cal <- df_cal %>%
    mutate(
      prob_trim = pmin(pmax(prob, eps), 1 - eps),
      logit_p   = qlogis(prob_trim)
    )
  
  cal_fit  <- glm(event ~ logit_p, data = df_cal, family = binomial())
  cal_tidy <- broom::tidy(cal_fit, conf.int = TRUE)
  
  inter_row <- cal_tidy %>% filter(term == "(Intercept)")
  slope_row <- cal_tidy %>% filter(term == "logit_p")
  
  hl_res <- ResourceSelection::hoslem.test(
    x = df_cal$event,
    y = df_cal$prob,
    g = g_hl
  )
  
  tibble(
    model          = model_name,
    recipe         = recipe_name,
    n_test         = nrow(df_cal),
    events_test    = sum(df_cal$event, na.rm = TRUE),
    brier          = brier_val,
    cal_intercept  = inter_row$estimate,
    cal_int_low    = inter_row$conf.low,
    cal_int_high   = inter_row$conf.high,
    cal_slope      = slope_row$estimate,
    cal_slope_low  = slope_row$conf.low,
    cal_slope_high = slope_row$conf.high,
    hl_chisq       = unname(hl_res$statistic),
    hl_df          = unname(hl_res$parameter),
    hl_p           = hl_res$p.value
  )
}

calib_stats_all <- pmap_dfr(
  .l = list(candidate_all$model, candidate_all$recipe),
  .f = function(m, r) {
    df_sub <- all_test_pred %>% filter(model == m, recipe == r)
    calc_calib_stats_one(df_sub, model_name = m, recipe_name = r, g_hl = 10)
  }
)

calib_stats_table <- calib_stats_all %>%
  mutate(
    `N (events)` = sprintf("%d (%d)", n_test, events_test),
    `Brier score` = round(brier, 3),
    `Calibration intercept (95% CI)` = sprintf("%.2f (%.2f, %.2f)", cal_intercept, cal_int_low, cal_int_high),
    `Calibration slope (95% CI)`     = sprintf("%.2f (%.2f, %.2f)", cal_slope, cal_slope_low, cal_slope_high),
    `H–L χ² (df)` = sprintf("%.1f (%d)", hl_chisq, hl_df),
    `H–L p-value` = formatC(hl_p, format = "f", digits = 3)
  ) %>%
  select(
    Model = model, Recipe = recipe, `N (events)`, `Brier score`,
    `Calibration intercept (95% CI)`, `Calibration slope (95% CI)`,
    `H–L χ² (df)`, `H–L p-value`
  )

write_csv(calib_stats_table,
          file.path(out_dir, paste0("Table_Sx_calibration_stats_all_candidates_", suffix_tag, ".csv")))

# Calibration plot per candidate (10 bins)
for (i in seq_len(nrow(candidate_all))) {
  m_i <- candidate_all$model[i]
  r_i <- candidate_all$recipe[i]
  
  df_i <- all_test_pred %>%
    filter(model == m_i, recipe == r_i) %>%
    mutate(prob = .data[[prob_col]],
           event = as.numeric(ev.ou2 == pos_level))
  
  cal_df_i <- df_i %>%
    mutate(bin = ntile(prob, 10)) %>%
    group_by(bin) %>%
    summarise(
      mean_pred = mean(prob, na.rm = TRUE),
      obs_rate  = mean(event, na.rm = TRUE),
      n         = n(),
      .groups   = "drop"
    )
  
  p_cal_i <- ggplot(cal_df_i, aes(x = mean_pred, y = obs_rate)) +
    geom_point() +
    geom_line() +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
    labs(
      x = "Predicted probability",
      y = "Observed event rate",
      title = paste0("Calibration – Model: ", m_i, ", recipe: ", r_i)
    ) +
    theme_minimal()
  
  ggsave(file.path(out_dir, paste0("calibration_", m_i, "_", r_i, "_", suffix_tag, ".png")),
         p_cal_i, width = 6, height = 5, dpi = 300)
}

###############################################################
# 11. DCA 
###############################################################
dca_thresholds <- seq(0.01, 0.30, by = 0.01)

cand_results <- pmap_dfr(
  .l = list(candidate_all$model, candidate_all$recipe),
  .f = function(m, r) {
    
    df_sub <- all_test_pred %>%
      filter(model == m, recipe == r) %>%
      mutate(
        prob  = .data[[prob_col]],
        event = as.numeric(ev.ou2 == pos_level)
      ) %>%
      select(event, prob)
    
    dca_obj <- rmda::decision_curve(
      formula    = event ~ prob,
      data       = df_sub,
      family     = binomial(),
      thresholds = dca_thresholds,
      confidence.intervals = 0,      # no confidence intervals for the full candidate set (faster)
      study.design = "cohort"
    )
    
    tibble(model = m, recipe = r, dca_obj = list(dca_obj))
  }
)

dca_list <- cand_results %>% pull(dca_obj)

p_dca_cand <- rmda::plot_decision_curve(
  dca_list,
  curve.names = paste(cand_results$model, cand_results$recipe),
  standardize = FALSE,
  xlab = "Threshold probability",
  ylab = "Net benefit"
)

ggsave(file.path(out_dir, paste0("dca_all_candidates_", suffix_tag, ".png")),
       p_dca_cand, width = 7, height = 5, dpi = 300)

###############################################################
# 11-B. DCA TABLE 
###############################################################

dca_1<-as.tibble(dca_list[[1]][["derived.data"]]) %>% 
  mutate(dca = "dca1")
dca_2<-as.tibble(dca_list[[2]][["derived.data"]]) %>% 
  mutate(dca = "dca2")
dca_3<-as.tibble(dca_list[[3]][["derived.data"]]) %>% 
  mutate(dca = "dca3")
dca_4<-as.tibble(dca_list[[4]][["derived.data"]]) %>% 
  mutate(dca = "dca4")

dca_tbl <-rbind(dca_1, dca_2, dca_3, dca_4)

write_csv(
  dca_all,
  file.path(out_dir, paste0("dca_all_", suffix_tag, ".csv"))
)

###############################################################
# 11-C. DCA ranking from analysis-room table -> top_id
###############################################################
# dca_tbl <- read_csv("data_out/dca_all_202560102.csv")  # server path redacted for release

thr_min <-0.01
thr_max <-0.10


dca_map <-tibble(
  dca=c("dca1", "dca2", "dca3", "dca4"),
  model_name = c(
    "Ridge-basic1",
    "Ridge-basic2",
    "Ridge-trans2",
    "Glmnet-trans3"
  )
)

dca_tbl2<-dca_tbl %>% 
  left_join(dca_map, by="dca")



trapz<-function(x, y){
  o<-order(x)
  x <-x[o]; y<-y[o]
  sum(diff(x) * (head(y,-1) +tail(y,-1))/2 , na.rm=TRUE)
}

dca_summary <-dca_tbl2 %>% 
  filter(thresholds >=thr_min, thresholds <=thr_max) %>% 
  group_by(model_name) %>% 
  arrange(thresholds, .by_group=TRUE) %>% 
  summarise(
    AU_sNB = trapz(thresholds, sNB),
    mean_sNB = mean(sNB, na.rm=TRUE),
    
    prop_sig = mean(sNB_lower >0, na.rm=TRUE),
    
    sNB_t01 = sNB[which.min(abs(thresholds - 0.01))],
    sNB_t05 = sNB[which.min(abs(thresholds - 0.05))],
    sNB_t10 = sNB[which.min(abs(thresholds - 0.10))],
    
    .groups = "drop"
  ) %>% 
  arrange(desc(AU_sNB), desc(mean_sNB), desc(prop_sig))

final_dca_model <-dca_summary %>% 
  arrange(desc(AU_sNB),desc(mean_sNB), desc(prop_sig)) %>% 
  slice(1) %>% 
  pull(model_name)

final_dca_model

readr::write_csv(
  dca_summary,
  file.path(out_dir, paste0("dca_summary_", suffix_tag, ".csv"))
)


# DCA plot
dca_ids <- dca_summary %>% pull(model_id)

plot_data <- dca_tbl2 %>%
  filter(model_id %in% dca_ids,
         threshold >= thr_min, threshold <= thr_max)

p_dca_top3_snb <- ggplot(plot_data, aes(x = threshold, y = snb, color = model_id)) +
  geom_line(linewidth = 1) +
  geom_ribbon(
    data = plot_data,
    aes(ymin = sNB_lower, ymax = sNB_upper),
    inherit.aes = FALSE,
    alpha = 0.2
  ) +
  labs(x = "Threshold probability", y = "Standardised net benefit (sNB)",
       title = "Decision curve analysis") +
  theme_bw()

ggsave(file.path(out_dir, paste0("dca_plot_", suffix_tag, ".png")),
       p_dca_snb, width = 7, height = 5, dpi = 300)

###############################################################
# 12. Confusion matrix & performance at model-specific threshold
###############################################################
sens_target <- 0.95

req_cols <- c("model","recipe","threshold","sens","spec","precision","f_meas")
missing_cols <- setdiff(req_cols, names(threshold_perf_wide_all))
if (length(missing_cols) > 0) {
  stop("threshold_perf_wide_all is missing columns: ", paste(missing_cols, collapse = ", "))
}

best_thr_tbl <- threshold_perf_wide_all %>%
  group_by(model, recipe) %>%
  mutate(meets_sens = !is.na(sens) & sens >= sens_target) %>%
  group_modify(~{
    df <- .x
    df_use <- if (any(df$meets_sens, na.rm = TRUE)) filter(df, meets_sens) else df
    df_use %>%
      arrange(desc(spec), desc(f_meas), desc(precision), threshold) %>%
      slice(1)
  }) %>%
  ungroup() %>%
  select(model, recipe, threshold, sens, spec, precision, f_meas, accuracy, recall, TP, FP, TN, FN)

write_csv(best_thr_tbl, file.path(out_dir, paste0("best_threshold_by_model_", suffix_tag, ".csv")))

best_thr_tbl_cand <- best_thr_tbl %>%
  inner_join(candidate_all %>% select(model, recipe), by = c("model","recipe"))

cm_all_optthr <- purrr::pmap_dfr(
  .l = list(best_thr_tbl_cand$model, best_thr_tbl_cand$recipe, best_thr_tbl_cand$threshold),
  .f = function(m, r, th_star) {
    
    df_sub <- all_test_pred %>%
      filter(model == m, recipe == r) %>%
      mutate(
        prob = .data[[prob_col]],
        .pred_class_thr = factor(
          ifelse(prob >= th_star, pos_level, neg_level),
          levels = levels(train_data$ev.ou2)
        )
      )
    
    cm <- yardstick::conf_mat(df_sub, truth = ev.ou2, estimate = .pred_class_thr)
    
    as_tibble(cm$table) %>%
      rename(truth = truth, predicted = predicted, n = n) %>%
      mutate(model = m, recipe = r, threshold = th_star)
  }
)

write_csv(cm_all_optthr,
          file.path(out_dir, paste0("confusion_matrix_all_candidates_optthr_", suffix_tag, ".csv")))

perf_optthr_tbl <- best_thr_tbl_cand %>%
  transmute(
    Model = model,
    Recipe = recipe,
    Threshold = threshold,
    Sensitivity = sens,
    Specificity = spec,
    Precision = precision,
    `F1 score` = f_meas,
    Accuracy = accuracy,
    TP, FP, TN, FN
  )

write_csv(perf_optthr_tbl,
          file.path(out_dir, paste0("performance_at_optthr_all_candidates_", suffix_tag, ".csv")))

###############################################################
# 13. Final summary table – candidate models
###############################################################
candidate_with_id <- candidate_all %>%
  mutate(wf_id = paste(model, recipe, sep = "_"))

hyperparam_cand <- hyperparam_all %>%
  right_join(candidate_with_id, by = c("model", "recipe", "wf_id"))

final_table <- candidate_with_id %>%
  left_join(
    test_metrics_wide %>%
      select(model, recipe, wf_id, pr_auc, roc_auc, accuracy, sens, spec, precision, f_meas, brier_class, mn_log_loss),
    by = c("model","recipe","wf_id")
  ) %>%
  left_join(
    calib_stats_all %>%
      select(model, recipe, brier, cal_intercept, cal_int_low, cal_int_high,
             cal_slope, cal_slope_low, cal_slope_high,
             hl_chisq, hl_df, hl_p),
    by = c("model","recipe")
  ) %>%
  left_join(hyperparam_cand, by = c("model","recipe","wf_id"))

write_csv(final_table, file.path(out_dir, paste0("final_results_candidates_", suffix_tag, ".csv")))

###############################################################
# 14. Optimism bootstrap (Top model only) – FIXED
###############################################################
top_wf <- wf_list[[top_id]]

# helper: compute PR_AUC & ROC_AUC using yardstick on (truth=ev.ou2, estimate=prob)
calc_perf_two <- function(df_pred) {
  n_class <- length(unique(df_pred$ev.ou2))
  if (n_class < 2L) {
    return(tibble(pr_auc = NA_real_, roc_auc = NA_real_))
  }
  met <- metric_set(pr_auc, roc_auc)
  met(df_pred, truth = ev.ou2, estimate = prob) %>%
    select(.metric, .estimate) %>%
    pivot_wider(names_from = .metric, values_from = .estimate)
}

# Apparent (train) performance
set.seed(42)
top_fit_app <- fit(top_wf, data = train_data)

app_pred <- predict(top_fit_app, new_data = train_data, type = "prob") %>%
  mutate(ev.ou2 = train_data$ev.ou2,
         prob   = .data[[prob_col]]) %>%
  select(ev.ou2, prob)

app_perf <- calc_perf_two(app_pred)

# Bootstrap optimism
B_boot <- 100

set.seed(42)
boot_optim <- purrr::map_dfr(
  1:B_boot,
  function(b) {
    idx_boot  <- sample(seq_len(nrow(train_data)), size = nrow(train_data), replace = TRUE)
    boot_data <- train_data[idx_boot, ]
    
    fit_b <- fit(top_wf, data = boot_data)
    
    pred_boot_boot <- predict(fit_b, new_data = boot_data, type = "prob") %>%
      mutate(ev.ou2 = boot_data$ev.ou2,
             prob   = .data[[prob_col]]) %>%
      select(ev.ou2, prob)
    perf_app_b <- calc_perf_two(pred_boot_boot)
    
    pred_boot_orig <- predict(fit_b, new_data = train_data, type = "prob") %>%
      mutate(ev.ou2 = train_data$ev.ou2,
             prob   = .data[[prob_col]]) %>%
      select(ev.ou2, prob)
    perf_orig_b <- calc_perf_two(pred_boot_orig)
    
    tibble(
      iter = b,
      pr_auc_app  = perf_app_b$pr_auc,
      pr_auc_orig = perf_orig_b$pr_auc,
      roc_auc_app  = perf_app_b$roc_auc,
      roc_auc_orig = perf_orig_b$roc_auc,
      pr_auc_optimism  = perf_app_b$pr_auc  - perf_orig_b$pr_auc,
      roc_auc_optimism = perf_app_b$roc_auc - perf_orig_b$roc_auc
    )
  }
)

optimism_summary <- boot_optim %>%
  summarise(
    pr_auc_opt_mean  = mean(pr_auc_optimism, na.rm = TRUE),
    roc_auc_opt_mean = mean(roc_auc_optimism, na.rm = TRUE)
  )

optim_corrected <- tibble(
  metric = c("pr_auc", "roc_auc"),
  apparent = c(app_perf$pr_auc, app_perf$roc_auc),
  optimism = c(optimism_summary$pr_auc_opt_mean, optimism_summary$roc_auc_opt_mean),
  optimism_corrected = apparent - optimism
)

write_csv(boot_optim, file.path(out_dir, paste0("optimism_bootstrap_iterations_topmodel_", suffix_tag, ".csv")))
write_csv(optim_corrected, file.path(out_dir, paste0("optimism_corrected_topmodel_", suffix_tag, ".csv")))

###############################################################
# 15. Explainability for ALL candidate workflows (XGB SHAP + GLM/GLMNET OR)
###############################################################
drop_if_exist <- function(df, cols){
  keep <- setdiff(names(df), cols)
  df[, keep, drop = FALSE]
}

pick_prob_col <- function(prob_df){
  pred_cols <- names(prob_df)[grepl("^\\.pred_", names(prob_df))]
  if (length(pred_cols) == 0) stop("No .pred_* columns found in type='prob' output.")
  if (".pred_1" %in% pred_cols) return(".pred_1")
  pred_cols[1]
}

get_engine_name <- function(wf){
  spec <- workflows::pull_workflow_spec(wf)
  eng  <- tryCatch(spec$engine, error = function(e) NA_character_)
  if (is.null(eng) || is.na(eng)) NA_character_ else eng
}

get_model_class <- function(wf){
  spec <- workflows::pull_workflow_spec(wf)
  class(spec)[1]
}

make_tag <- function(wf_key, engine, model_class){
  paste0(wf_key, "__", model_class, "__", engine)
}

is_linear_engine <- function(engine) engine %in% c("glm", "glmnet")
is_xgb_engine    <- function(engine) engine %in% c("xgboost")

set.seed(42)
n_explain_default <- 500L
nsim_default <- 50L

wf_keys <- names(wf_list)
if (is.null(wf_keys)) stop("wf_list must be a named list.")

for (wf_key in wf_keys) {
  wf_i <- wf_list[[wf_key]]
  
  engine_i      <- get_engine_name(wf_i)
  model_class_i <- get_model_class(wf_i)
  tag_i         <- make_tag(wf_key, engine_i, model_class_i)
  
  # (A) SHAP for xgboost
  if (is_xgb_engine(engine_i) && requireNamespace("fastshap", quietly = TRUE)) {
    
    X_test <- test_data %>% drop_if_exist(c("ev.ou2", ".id", "row_test"))
    n_explain   <- min(n_explain_default, nrow(X_test))
    idx_explain <- sample(seq_len(nrow(X_test)), size = n_explain)
    X_explain   <- X_test[idx_explain, , drop = FALSE]
    
    pred_fun <- function(object, newdata) {
      prob_df <- predict(object, new_data = newdata, type = "prob")
      pc <- pick_prob_col(prob_df)
      prob_df %>% pull(pc) %>% as.numeric()
    }
    
    set.seed(42)
    shap_mat <- fastshap::explain(
      object       = wf_i,
      X            = X_explain,
      pred_wrapper = pred_fun,
      nsim         = nsim_default
    )
    
    shap_long <- shap_mat %>%
      as_tibble() %>%
      mutate(.row = row_number()) %>%
      pivot_longer(cols = - .row, names_to = "feature", values_to = "phi") %>%
      left_join(
        X_explain %>%
          as_tibble() %>%
          mutate(.row = row_number()) %>%
          pivot_longer(cols = - .row, names_to = "feature", values_to = "value"),
        by = c(".row", "feature")
      )
    
    shap_importance <- shap_long %>%
      group_by(feature) %>%
      summarise(mean_abs_phi = mean(abs(phi), na.rm = TRUE), .groups = "drop") %>%
      arrange(desc(mean_abs_phi))
    
    write_csv(shap_importance,
              file.path(out_dir, paste0("shap_importance_", tag_i, "_", suffix_tag, ".csv")))
    
    p_shap_imp <- shap_importance %>%
      slice_head(n = 20) %>%
      ggplot(aes(x = reorder(feature, mean_abs_phi), y = mean_abs_phi)) +
      geom_col() +
      coord_flip() +
      labs(x = "Feature", y = "Mean |SHAP value|",
           title = paste0("Global importance (SHAP) – ", wf_key)) +
      theme_minimal()
    
    ggsave(file.path(out_dir, paste0("shap_importance_", tag_i, "_", suffix_tag, ".png")),
           p_shap_imp, width = 7, height = 5, dpi = 300)
    
    if (requireNamespace("shapviz", quietly = TRUE)) {
      sv <- shapviz::shapviz(shap = as.matrix(shap_mat), X = X_explain)
      ggsave(file.path(out_dir, paste0("shap_summary_", tag_i, "_", suffix_tag, ".png")),
             shapviz::autoplot(sv, kind = "summary"),
             width = 7, height = 5, dpi = 300)
      ggsave(file.path(out_dir, paste0("shap_bar_", tag_i, "_", suffix_tag, ".png")),
             shapviz::autoplot(sv, kind = "bar"),
             width = 7, height = 5, dpi = 300)
    }
  }
  
  # (B) Coef/OR for glm/glmnet engines
  if (is_linear_engine(engine_i)) {
    wf_fit_i <- fit(wf_i, data = train_data)
    fit_i <- workflows::extract_fit_parsnip(wf_fit_i)
    
    coef_tbl_i <- tryCatch({
      broom::tidy(fit_i, exponentiate = TRUE, conf.int = TRUE) %>%
        filter(term != "(Intercept)") %>%
        arrange(desc(abs(log(estimate))))
    }, error = function(e){
      broom::tidy(fit_i, exponentiate = TRUE, conf.int = FALSE) %>%
        filter(term != "(Intercept)") %>%
        arrange(desc(abs(log(estimate))))
    })
    
    write_csv(coef_tbl_i,
              file.path(out_dir, paste0("coef_OR_", tag_i, "_", suffix_tag, ".csv")))
    
    has_ci <- all(c("conf.low","conf.high") %in% names(coef_tbl_i))
    
    p_coef_i <- coef_tbl_i %>%
      slice_head(n = 25) %>%
      ggplot(aes(x = reorder(term, estimate), y = estimate)) +
      { if (has_ci) geom_pointrange(aes(ymin = conf.low, ymax = conf.high)) else geom_point() } +
      geom_hline(yintercept = 1, linetype = "dashed") +
      coord_flip() +
      labs(x = "Predictor",
           y = if (has_ci) "Odds ratio (95% CI)" else "Odds ratio",
           title = paste0("Effect plot – ", wf_key)) +
      theme_minimal()
    
    ggsave(file.path(out_dir, paste0("coef_OR_", tag_i, "_", suffix_tag, ".png")),
           p_coef_i, width = 7, height = 5, dpi = 300)
  }
}

###############################################################
# 16. Recalibration (Top model only) + pre/post comparison + DCA raw vs recal
###############################################################
clip_prob <- function(p, eps = 1e-15) pmin(pmax(p, eps), 1 - eps)

calc_citl_slope <- function(df, y_col = "ev.ou2", p_col = "prob", pos_level){
  y <- as.numeric(df[[y_col]] == pos_level)
  p <- clip_prob(df[[p_col]])
  lp <- qlogis(p)
  
  # CITL: glm(y ~ 1, offset=lp)
  citl_fit <- glm(y ~ 1, offset = lp, family = binomial())
  citl <- coef(citl_fit)[1]
  
  # slope: glm(y ~ lp)
  slope_fit <- glm(y ~ lp, family = binomial())
  slope <- coef(slope_fit)[2]
  
  tibble(citl = unname(citl), slope = unname(slope))
}

calc_perf_metrics <- function(df, y_col = "ev.ou2", p_col = "prob", pos_level){
  y <- as.numeric(df[[y_col]] == pos_level)
  p <- clip_prob(df[[p_col]])
  brier <- mean((y - p)^2, na.rm = TRUE)
  mn_log_loss <- -mean(y*log(p) + (1 - y)*log(1 - p), na.rm = TRUE)
  tibble(brier = brier, mn_log_loss = mn_log_loss)
}

# Fit top model on TRAIN
top_fit <- fit(top_wf, data = train_data)

# Raw probs on train/test
pred_train_raw <- predict(top_fit, new_data = train_data, type = "prob") %>%
  mutate(ev.ou2 = train_data$ev.ou2) %>%
  transmute(ev.ou2 = ev.ou2, prob = .data[[prob_col]])

pred_test_raw <- predict(top_fit, new_data = test_data, type = "prob") %>%
  mutate(ev.ou2 = test_data$ev.ou2) %>%
  transmute(ev.ou2 = ev.ou2, prob = .data[[prob_col]])

# Recalibration model on TRAIN: y ~ logit(p)
train_cal_df <- pred_train_raw %>%
  mutate(prob_trim = clip_prob(prob),
         logit_p   = qlogis(prob_trim),
         y         = as.numeric(ev.ou2 == pos_level))

recal_fit <- glm(y ~ logit_p, data = train_cal_df, family = binomial())
recal_coef <- broom::tidy(recal_fit, conf.int = TRUE)
write_csv(recal_coef, file.path(out_dir, paste0("recalibration_coef_topmodel_", suffix_tag, ".csv")))

apply_recal <- function(df_prob, recal_fit){
  df_prob %>%
    mutate(
      prob_trim = clip_prob(prob),
      logit_p   = qlogis(prob_trim),
      lp_cal    = predict(recal_fit, newdata = tibble(logit_p = logit_p), type = "link"),
      prob_cal  = plogis(lp_cal)
    )
}

pred_train_both <- apply_recal(pred_train_raw, recal_fit) %>%
  rename(prob_raw = prob) %>%
  select(ev.ou2, prob_raw, prob_cal)

pred_test_both  <- apply_recal(pred_test_raw, recal_fit) %>%
  rename(prob_raw = prob) %>%
  select(ev.ou2, prob_raw, prob_cal)

write_csv(pred_test_both,  file.path(out_dir, paste0("pred_test_raw_vs_recal_topmodel_", suffix_tag, ".csv")))
write_csv(pred_train_both, file.path(out_dir, paste0("pred_train_raw_vs_recal_topmodel_", suffix_tag, ".csv")))

# Compare metrics on TEST: raw vs recal
perf_raw <- bind_cols(
  calc_perf_metrics(pred_test_both %>% transmute(ev.ou2, prob = prob_raw), pos_level = pos_level),
  calc_citl_slope( pred_test_both %>% transmute(ev.ou2, prob = prob_raw), pos_level = pos_level)
) %>% mutate(version = "Raw")

perf_recal <- bind_cols(
  calc_perf_metrics(pred_test_both %>% transmute(ev.ou2, prob = prob_cal), pos_level = pos_level),
  calc_citl_slope( pred_test_both %>% transmute(ev.ou2, prob = prob_cal), pos_level = pos_level)
) %>% mutate(version = "Recalibrated")

perf_compare_tbl <- bind_rows(perf_raw, perf_recal) %>%
  mutate(
    model_id = top_id,
    n_test = nrow(test_data),
    events_test = sum(test_data$ev.ou2 == pos_level, na.rm = TRUE)
  ) %>%
  relocate(model_id, version, n_test, events_test)

write_csv(perf_compare_tbl,
          file.path(out_dir, paste0("performance_raw_vs_recal_topmodel_", suffix_tag, ".csv")))

# Calibration plots (binned) raw vs recal (same axis range)
make_calib_plot_df <- function(df, p_col, n_bins = 10){
  df %>%
    transmute(ev.ou2 = ev.ou2,
              p      = .data[[p_col]],
              y      = as.numeric(ev.ou2 == pos_level)) %>%
    mutate(p = clip_prob(p)) %>%
    mutate(bin = ntile(p, n_bins)) %>%
    group_by(bin) %>%
    summarise(mean_pred = mean(p, na.rm = TRUE),
              obs_rate  = mean(y, na.rm = TRUE),
              n = n(),
              .groups = "drop")
}

cal_raw_df   <- make_calib_plot_df(pred_test_both, "prob_raw", n_bins = 10) %>% mutate(version="Raw")
cal_recal_df <- make_calib_plot_df(pred_test_both, "prob_cal", n_bins = 10) %>% mutate(version="Recalibrated")
cal_plot_df  <- bind_rows(cal_raw_df, cal_recal_df)

x_max <- max(cal_plot_df$mean_pred, na.rm = TRUE)
y_max <- max(cal_plot_df$obs_rate,  na.rm = TRUE)

p_cal_raw <- ggplot(cal_raw_df, aes(x = mean_pred, y = obs_rate)) +
  geom_point() + geom_line() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
  coord_cartesian(xlim = c(0, x_max), ylim = c(0, y_max)) +
  labs(x = "Predicted probability", y = "Observed event rate",
       title = paste0("Calibration (Raw) – Top model: ", top_id)) +
  theme_minimal()

p_cal_recal <- ggplot(cal_recal_df, aes(x = mean_pred, y = obs_rate)) +
  geom_point() + geom_line() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
  coord_cartesian(xlim = c(0, x_max), ylim = c(0, y_max)) +
  labs(x = "Predicted probability", y = "Observed event rate",
       title = paste0("Calibration (Recalibrated) – Top model: ", top_id)) +
  theme_minimal()

ggsave(file.path(out_dir, paste0("calibration_raw_topmodel_", suffix_tag, ".png")),
       p_cal_raw, width = 6, height = 5, dpi = 300)
ggsave(file.path(out_dir, paste0("calibration_recal_topmodel_", suffix_tag, ".png")),
       p_cal_recal, width = 6, height = 5, dpi = 300)

# DCA raw vs recal (test; 0.01–0.10) + CI
dca_thresholds_final <- seq(0.01, 0.10, by = 0.01)

dca_df_raw <- pred_test_both %>%
  transmute(event = as.numeric(ev.ou2 == pos_level),
            prob  = clip_prob(prob_raw))

dca_df_recal <- pred_test_both %>%
  transmute(event = as.numeric(ev.ou2 == pos_level),
            prob  = clip_prob(prob_cal))

dc_raw <- rmda::decision_curve(
  event ~ prob, data = dca_df_raw,
  thresholds = dca_thresholds_final,
  confidence.intervals = 0.95,
  study.design = "cohort"
)

dc_recal <- rmda::decision_curve(
  event ~ prob, data = dca_df_recal,
  thresholds = dca_thresholds_final,
  confidence.intervals = 0.95,
  study.design = "cohort"
)

p_dca_top <- rmda::plot_decision_curve(
  list(Raw = dc_raw, Recalibrated = dc_recal),
  curve.names = c("Raw", "Recalibrated"),
  standardize = TRUE,
  xlab = "Threshold probability",
  ylab = "Standardised net benefit (sNB)"
)

ggsave(file.path(out_dir, paste0("dca_raw_vs_recal_topmodel_", suffix_tag, ".png")),
       p_dca_top, width = 7, height = 5, dpi = 300)

extract_rmda_curve <- function(dc_obj, label){
  dd <- dc_obj$derived.data
  as_tibble(dd) %>% mutate(version = label)
}

dca_top_tbl <- bind_rows(
  extract_rmda_curve(dc_raw, "Raw"),
  extract_rmda_curve(dc_recal, "Recalibrated")
) %>%
  mutate(model_id = top_id)

write_csv(dca_top_tbl,
          file.path(out_dir, paste0("dca_table_raw_vs_recal_topmodel_", suffix_tag, ".csv")))

###############################################################
# 17. SAVE RDS PACKAGE (similar spirit to your previous RDS)
###############################################################
saveRDS(
  list(
    # identifiers
    suffix_tag = suffix_tag,
    prob_col   = prob_col,
    pos_level  = pos_level,
    neg_level  = neg_level,
    
    # core data objects
    data_split = data_split,
    train_data = train_data,
    test_data  = test_data,
    
    # CV/test results
    cv_summary_all     = cv_summary_all,
    test_metrics_all   = test_metrics_all,
    test_metrics_wide  = test_metrics_wide,
    all_test_pred      = all_test_pred,
    candidate_all      = candidate_all,
    threshold_perf_wide_all = threshold_perf_wide_all,
    subgroup_perf_all  = subgroup_perf_all,
    calib_stats_all    = calib_stats_all,
    final_table_candidates = final_table,
    hyperparam_all     = hyperparam_all,
    
    # analysis-room DCA ranking
    dca_map     = dca_map,
    dca_summary = dca_summary,
    top_id      = top_id,
    
    # top model workflow + fit
    top_wf      = top_wf,
    top_fit     = top_fit,
    
    # optimism bootstrap
    boot_optim         = boot_optim,
    optim_corrected    = optim_corrected,
    
    # recalibration outputs
    recal_fit          = recal_fit,
    recal_coef         = recal_coef,
    pred_train_both    = pred_train_both,
    pred_test_both     = pred_test_both,
    perf_compare_tbl   = perf_compare_tbl,
    
    # DCA raw vs recal
    dc_raw             = dc_raw,
    dc_recal           = dc_recal,
    dca_top_tbl        = dca_top_tbl
  ),
  file = file.path(out_dir, paste0("aosd_mortality_pipeline_complete_", suffix_tag, ".rds"))
)

sessioninfo::session_info() %>%
  capture.output(file = file.path(out_dir, paste0("session_info_aosd_ml_complete_", suffix_tag, ".txt")))

###############################################################
# END
###############################################################

date_tag <-"20260106"

csv_files_20260106 <-list.files(
  path = out_dir,
  pattern = paste0(date_tag, ".*\\.csv$"),
  full.name = TRUE
)

length(csv_files_20260106)
csv_files_20260106

wb<-createWorkbook()

for (f in csv_files_20260106){
  sheet_name <-basename(f) %>% 
    str_remove("\\.csv$") %>% 
    str_remove(paste0("_", date_tag, "$")) %>% 
    str_sub(1,31)
  
  message("Adding sheet: ", sheet_name)
  
  df<-read_csv(f, show_col_types=FALSE)
  
  addWorksheet(wb, sheet_name)
  writeData(wb, sheet=sheet_name, x=df)
}


xlsx_file <-file.path(
  out_dir,
  paste0("AOSD_ML_results_", date_tag, ".xlsx")
)

saveWorkbook(wb, xlsx_file, overwrite=TRUE)

xlsx_file