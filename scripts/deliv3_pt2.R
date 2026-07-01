############################################################
# Song energy prediction - R alternative implementation
#
# One script runs three imputation tracks, each with a single-stage model
# suite and a two-stage (residual learning) variant:
#   A) Simple imputation  (median for numeric, "(Missing)" for categorical)
#   B) KNN imputation     (VIM::kNN)
#   C) missForest         (missForest::missForest)
#
# Data policy (per the assignment):
#   - Train: df1 (4 features, 950 obs) + df2 (9 features, 50 obs)
#   - Validation: dfval (9 features, 4000 obs)  [never used for fitting]
#   - Held-out test: Xtest (9 features, no Energy) [predictions only]
#
# CSV inputs are read from ./data and outputs are written to ./results, so run
# this from the repository root. The primary results reported in the write-up
# come from the Python pipeline; this script is a cross-language cross-check.
############################################################

set.seed(15072)

DATA_DIR    <- "data"
RESULTS_DIR <- "results"

# -------------------------
# Packages
# -------------------------
needed <- c(
  "tidyverse", "data.table", "caret", "glmnet", "Matrix",
  "rpart", "rpart.plot", "ranger", "xgboost",
  "yardstick", "vip", "pdp",
  "VIM", "missForest"
)
installed <- rownames(installed.packages())
for (pkg in needed) if (!pkg %in% installed) install.packages(pkg, dependencies = TRUE)

suppressPackageStartupMessages({
  library(tidyverse); library(data.table); library(caret); library(glmnet); library(Matrix)
  library(rpart); library(rpart.plot); library(ranger); library(xgboost)
  library(yardstick); library(vip); library(pdp)
  library(VIM); library(missForest)
})

# -------------------------
# Load datasets
# -------------------------
df1   <- read.csv(file.path(DATA_DIR, "df1.csv"))
df2   <- read.csv(file.path(DATA_DIR, "df2.csv"))
dfval <- read.csv(file.path(DATA_DIR, "dfval.csv"))
Xtest <- read.csv(file.path(DATA_DIR, "Xtest.csv"))

TARGET <- "Energy"
stopifnot(TARGET %in% names(df2), TARGET %in% names(dfval))

# -------------------------
# Harmonize columns: build the full 9-feature predictor set and align df1
# -------------------------
all_pred_cols <- setdiff(union(names(df2), names(dfval)), TARGET)
for (nm in all_pred_cols) if (!nm %in% names(df1)) df1[[nm]] <- NA
ord_cols_train_df1 <- c(all_pred_cols, intersect(TARGET, names(df1)))
ord_cols_train_df2 <- c(all_pred_cols, TARGET)
ord_cols_val       <- c(all_pred_cols, TARGET)
ord_cols_xtest     <- all_pred_cols

df1   <- df1[, ord_cols_train_df1, drop = FALSE]
df2   <- df2[, ord_cols_train_df2, drop = FALSE]
dfval <- dfval[, ord_cols_val,     drop = FALSE]
Xtest <- Xtest[, ord_cols_xtest,   drop = FALSE]

train_union <- bind_rows(
  df1 %>% mutate(.where = "df1"),
  df2 %>% mutate(.where = "df2")
)

# -------------------------
# Utilities
# -------------------------
ensure_dir <- function(path) if (!dir.exists(path)) dir.create(path, recursive = TRUE)

rmse_vec <- function(truth, estimate) sqrt(mean((truth - estimate)^2))
mae_vec  <- function(truth, estimate) mean(abs(truth - estimate))
osr2_vec <- function(truth, estimate) {
  ssr <- sum((truth - estimate)^2)
  sst <- sum((truth - mean(truth))^2)
  1 - ssr / sst
}
collect_metrics <- function(name, truth, pred) {
  tibble(model = name, RMSE = rmse_vec(truth, pred), MAE = mae_vec(truth, pred),
         OSR2 = osr2_vec(truth, pred))
}

# Full single-stage suite given prepared (imputed + scaled) train/val/xtest.
run_single_stage_suite <- function(train_df, val_df, xtest_df, target, outdir, label_suffix = "") {
  ensure_dir(outdir)
  model_results <- list()
  base_formula <- as.formula(paste(target, "~ ."))

  # 1) OLS
  ols_fit <- lm(base_formula, data = train_df)
  ols_pred <- predict(ols_fit, newdata = val_df)
  model_results[[paste0("OLS_Baseline", label_suffix)]] <-
    collect_metrics(paste0("OLS_Baseline", label_suffix), val_df[[target]], ols_pred)

  # 2) Polynomial + interactions
  poly_formula <- as.formula(paste(target, "~ (.)^2"))
  X_train <- model.matrix(poly_formula, data = train_df)
  X_val   <- model.matrix(poly_formula, data = val_df)
  nzv <- nearZeroVar(X_train)
  if (length(nzv)) { X_train <- X_train[, -nzv, drop = FALSE]; X_val <- X_val[, -nzv, drop = FALSE] }
  poly_lm <- lm.fit(x = X_train, y = train_df[[target]])
  poly_pred <- as.vector(X_val %*% coef(poly_lm))
  model_results[[paste0("OLS_Poly_Int", label_suffix)]] <-
    collect_metrics(paste0("OLS_Poly_Int", label_suffix), val_df[[target]], poly_pred)

  # 3) Regularized linear models (glmnet)
  Xtr <- X_train[, colnames(X_train) != "(Intercept)", drop = FALSE]
  Xte <- X_val[,   colnames(X_val)   != "(Intercept)", drop = FALSE]
  ytr <- train_df[[target]]

  cv_lasso <- cv.glmnet(Xtr, ytr, alpha = 1, nfolds = 10)
  lasso_pred <- as.vector(predict(cv_lasso, newx = Xte, s = "lambda.min"))
  model_results[[paste0("Lasso_CV", label_suffix)]] <-
    collect_metrics(paste0("Lasso_CV", label_suffix), val_df[[target]], lasso_pred)

  cv_ridge <- cv.glmnet(Xtr, ytr, alpha = 0, nfolds = 10)
  ridge_pred <- as.vector(predict(cv_ridge, newx = Xte, s = "lambda.min"))
  model_results[[paste0("Ridge_CV", label_suffix)]] <-
    collect_metrics(paste0("Ridge_CV", label_suffix), val_df[[target]], ridge_pred)

  ctrl <- trainControl(method = "cv", number = 10)
  elastic_grid <- expand.grid(alpha = seq(0.1, 0.9, by = 0.2),
                              lambda = 10^seq(-3, 1, length.out = 25))
  en_fit <- train(x = Xtr, y = ytr, method = "glmnet", trControl = ctrl,
                  tuneGrid = elastic_grid, metric = "RMSE")
  en_pred <- as.vector(predict(en_fit, newdata = Xte))
  model_results[[paste0("ElasticNet_CV", label_suffix)]] <-
    collect_metrics(paste0("ElasticNet_CV", label_suffix), val_df[[target]], en_pred)

  # 4) CART
  cart_ctrl <- trainControl(method = "cv", number = 10)
  cart_grid <- expand.grid(cp = seq(0, 0.04, by = 0.002))
  cart_fit <- train(base_formula, data = train_df, method = "rpart",
                    trControl = cart_ctrl, tuneGrid = cart_grid, metric = "RMSE")
  cart_pred <- predict(cart_fit, newdata = val_df)
  model_results[[paste0("CART_CV", label_suffix)]] <-
    collect_metrics(paste0("CART_CV", label_suffix), val_df[[target]], cart_pred)

  # 5) Random forest
  rf_ctrl <- trainControl(method = "cv", number = 5)
  rf_grid <- expand.grid(mtry = pmax(1, floor(sqrt(ncol(train_df) - 1))),
                         splitrule = c("variance"), min.node.size = c(5, 10, 20))
  rf_fit <- train(base_formula, data = train_df, method = "ranger",
                  trControl = rf_ctrl, tuneGrid = rf_grid, metric = "RMSE",
                  importance = "permutation", num.trees = 500)
  rf_pred <- predict(rf_fit, newdata = val_df)
  model_results[[paste0("RF_CV", label_suffix)]] <-
    collect_metrics(paste0("RF_CV", label_suffix), val_df[[target]], rf_pred)

  # 6) XGBoost
  mm_train <- model.matrix(base_formula, data = train_df)[, -1]
  mm_val   <- model.matrix(base_formula, data = val_df)[, -1]
  xgb_ctrl <- trainControl(method = "cv", number = 5)
  xgb_grid <- expand.grid(nrounds = c(200, 400), max_depth = c(3, 5), eta = c(0.05, 0.1),
                          gamma = 0, colsample_bytree = c(0.7, 1.0),
                          min_child_weight = c(1, 5), subsample = c(0.7, 1.0))
  xgb_fit <- train(x = mm_train, y = train_df[[target]], method = "xgbTree",
                   trControl = xgb_ctrl, tuneGrid = xgb_grid, metric = "RMSE", verbose = FALSE)
  xgb_pred <- predict(xgb_fit, newdata = mm_val)
  model_results[[paste0("XGB_CV", label_suffix)]] <-
    collect_metrics(paste0("XGB_CV", label_suffix), val_df[[target]], xgb_pred)

  # Simple top-2 averaging ensemble
  metrics_tbl <- bind_rows(model_results) %>% arrange(desc(OSR2))
  top2 <- metrics_tbl %>% slice(1:2) %>% pull(model)
  pred_map <- list(
    !!paste0("OLS_Baseline", label_suffix)  := ols_pred,
    !!paste0("OLS_Poly_Int", label_suffix)  := poly_pred,
    !!paste0("Lasso_CV", label_suffix)      := lasso_pred,
    !!paste0("Ridge_CV", label_suffix)      := ridge_pred,
    !!paste0("ElasticNet_CV", label_suffix) := en_pred,
    !!paste0("CART_CV", label_suffix)       := cart_pred,
    !!paste0("RF_CV", label_suffix)         := rf_pred,
    !!paste0("XGB_CV", label_suffix)        := xgb_pred
  )
  if (length(top2) == 2) {
    ens_pred <- (pred_map[[top2[1]]] + pred_map[[top2[2]]]) / 2
    model_results[[paste0("Ensemble_Top2", label_suffix)]] <-
      collect_metrics(paste0("Ensemble_Top2", label_suffix), val_df[[target]], ens_pred)
    metrics_tbl <- bind_rows(model_results) %>% arrange(desc(OSR2))
  }

  # Diagnostic plots for the best model
  best_model <- metrics_tbl$model[1]
  best_pred  <- if (best_model == paste0("Ensemble_Top2", label_suffix)) ens_pred else pred_map[[best_model]]
  res_df <- tibble(truth = val_df[[target]], pred = best_pred, resid = truth - pred)
  p1 <- ggplot(res_df, aes(x = pred, y = truth)) +
    geom_point(alpha = 0.6) + geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    labs(title = paste0("Observed vs Predicted - ", best_model), x = "Predicted", y = "Observed") +
    theme_minimal()
  p2 <- ggplot(res_df, aes(x = pred, y = resid)) +
    geom_point(alpha = 0.6) + geom_hline(yintercept = 0, linetype = "dashed") +
    labs(title = paste0("Residuals vs Predicted - ", best_model), x = "Predicted", y = "Residual") +
    theme_minimal()
  ggsave(file.path(outdir, "obs_vs_pred_best.png"), p1, width = 7, height = 5, dpi = 150)
  ggsave(file.path(outdir, "residuals_vs_pred_best.png"), p2, width = 7, height = 5, dpi = 150)

  # Predict Xtest with the best model
  best_fit_obj <- switch(best_model,
    !!paste0("OLS_Baseline", label_suffix)  := ols_fit,
    !!paste0("CART_CV", label_suffix)       := cart_fit,
    !!paste0("RF_CV", label_suffix)         := rf_fit,
    !!paste0("XGB_CV", label_suffix)        := xgb_fit,
    !!paste0("ElasticNet_CV", label_suffix) := en_fit,
    !!paste0("Ridge_CV", label_suffix)      := cv_ridge,
    !!paste0("Lasso_CV", label_suffix)      := cv_lasso,
    ols_fit
  )
  if (best_model %in% c(paste0("XGB_CV", label_suffix))) {
    mm_xtest <- model.matrix(base_formula, data = xtest_df)[, -1]
    xpred <- predict(best_fit_obj, newdata = mm_xtest)
  } else if (best_model %in% c(paste0("Lasso_CV", label_suffix),
                               paste0("Ridge_CV", label_suffix),
                               paste0("ElasticNet_CV", label_suffix))) {
    X_val_like <- model.matrix(poly_formula, data = xtest_df)
    X_val_like <- X_val_like[, colnames(X_val_like) != "(Intercept)", drop = FALSE]
    xpred <- as.vector(predict(best_fit_obj, newx = X_val_like,
                               s = if (best_model == paste0("ElasticNet_CV", label_suffix)) NULL else "lambda.min"))
  } else {
    xpred <- predict(best_fit_obj, newdata = xtest_df)
  }
  write.csv(xpred, file.path(outdir, "Xtest_predictions.csv"), row.names = FALSE)

  write.csv(bind_rows(model_results) %>% arrange(desc(OSR2)),
            file.path(outdir, "model_comparison_metrics.csv"), row.names = FALSE)
  bind_rows(model_results) %>% arrange(desc(OSR2))
}

# Two-stage residual learning: stage 1 baseline on df1 (common feats), stage 2
# learns the residual on df2 using all features plus the baseline.
run_two_stage <- function(df1_pre, df2_pre, val_pre, xtest_pre, common_feats, target, outdir) {
  ensure_dir(outdir)

  f1 <- as.formula(paste(target, "~", paste(common_feats, collapse = "+")))
  mm1_tr <- model.matrix(f1, data = df1_pre)[, -1]
  y1     <- df1_pre[[target]]
  cv1    <- cv.glmnet(mm1_tr, y1, alpha = 0.5, nfolds = 10)

  baseline_df2   <- as.vector(predict(cv1, newx = model.matrix(f1, data = df2_pre)[, -1], s = "lambda.min"))
  baseline_val   <- as.vector(predict(cv1, newx = model.matrix(f1, data = val_pre)[, -1], s = "lambda.min"))
  baseline_xtest <- as.vector(predict(cv1, newx = model.matrix(f1, data = xtest_pre)[, -1], s = "lambda.min"))

  df2_stage2 <- df2_pre %>% mutate(baseline = baseline_df2, resid = .data[[target]] - baseline)
  f2 <- as.formula("resid ~ . - Energy")
  mm2_tr <- model.matrix(f2, data = df2_stage2)[, -1]
  y2     <- df2_stage2$resid
  cv2    <- cv.glmnet(mm2_tr, y2, alpha = 0.5, nfolds = 10)

  val_stage2 <- val_pre %>% mutate(baseline = baseline_val)
  x_stage2   <- xtest_pre %>% mutate(baseline = baseline_xtest)
  mm2_val <- model.matrix(f2, data = val_stage2)[, -1]
  mm2_x   <- model.matrix(f2, data = x_stage2)[, -1]

  resid_val <- as.vector(predict(cv2, newx = mm2_val, s = "lambda.min"))
  resid_x   <- as.vector(predict(cv2, newx = mm2_x,   s = "lambda.min"))
  pred_val  <- baseline_val + resid_val
  pred_x    <- baseline_xtest + resid_x

  metrics <- collect_metrics("TwoStage_EN", val_pre[[target]], pred_val)
  write.csv(metrics, file.path(outdir, "two_stage_metrics.csv"), row.names = FALSE)
  write.csv(pred_x, file.path(outdir, "Xtest_predictions_two_stage.csv"), row.names = FALSE)
  metrics
}

# -------------------------
# Imputation strategies (target excluded from imputation)
# -------------------------
impute_simple <- function(df) {
  out <- df
  char_cols <- names(out)[vapply(out, is.character, TRUE)]
  if (length(char_cols)) out[char_cols] <- lapply(out[char_cols], as.factor)
  for (nm in names(out)) {
    if (nm == TARGET) next
    if (is.numeric(out[[nm]])) out[[nm]][is.na(out[[nm]])] <- median(out[[nm]], na.rm = TRUE)
    if (is.factor(out[[nm]]))  levels(out[[nm]]) <- union(levels(out[[nm]]), "(Missing)")
    if (is.factor(out[[nm]]))  out[[nm]][is.na(out[[nm]])] <- "(Missing)"
  }
  out
}

impute_knn <- function(df, k = 5) {
  out <- df
  if (TARGET %in% names(out)) {
    y <- out[[TARGET]]; out[[TARGET]] <- NULL
    out <- VIM::kNN(out, k = k, imp_var = FALSE)
    out[[TARGET]] <- y
  } else {
    out <- VIM::kNN(out, k = k, imp_var = FALSE)
  }
  out
}

impute_missforest <- function(df) {
  out <- df
  if (TARGET %in% names(out)) {
    y <- out[[TARGET]]; out[[TARGET]] <- NULL
    out <- missForest(out)$ximp
    out[[TARGET]] <- y
  } else {
    out <- missForest(out)$ximp
  }
  out
}

# -------------------------
# Scaling: fit on TRAIN, apply to VAL and XTEST
# -------------------------
scale_by_train <- function(train_df, val_df, xtest_df) {
  num_cols <- names(train_df)[vapply(train_df, is.numeric, TRUE)]
  num_cols <- setdiff(num_cols, TARGET)
  scaler <- preProcess(train_df[, num_cols, drop = FALSE], method = c("center", "scale"))
  train_df[, num_cols] <- predict(scaler, train_df[, num_cols, drop = FALSE])
  val_df[,   num_cols] <- predict(scaler, val_df[,   num_cols, drop = FALSE])
  xtest_df[, num_cols] <- predict(scaler, xtest_df[, num_cols, drop = FALSE])
  list(train = train_df, val = val_df, xtest = xtest_df)
}

# -------------------------
# Run each track (Simple / KNN / missForest), single-stage and two-stage
# -------------------------
tracks <- list(
  Simple     = impute_simple,
  KNN        = function(df) impute_knn(df, k = 5),
  missForest = impute_missforest
)

summary_rows <- list()

for (track_name in names(tracks)) {
  message("\n=== Running track: ", track_name, " ===")
  outdir <- file.path(RESULTS_DIR, tolower(track_name)); ensure_dir(outdir)

  df1_imp   <- tracks[[track_name]](df1)
  df2_imp   <- tracks[[track_name]](df2)
  dfval_imp <- tracks[[track_name]](dfval)
  Xtest_imp <- tracks[[track_name]](Xtest)

  train_imp <- bind_rows(df1_imp %>% mutate(.where = "df1"), df2_imp %>% mutate(.where = "df2"))
  scaled <- scale_by_train(train_imp, dfval_imp, Xtest_imp)
  train_s <- scaled$train; val_s <- scaled$val; x_s <- scaled$xtest

  train_ss <- train_s %>% select(-.where) %>% filter(!is.na(.data[[TARGET]]))
  val_ss   <- val_s
  x_ss     <- x_s

  metrics_single <- run_single_stage_suite(train_ss, val_ss, x_ss, TARGET, outdir)
  summary_rows[[paste0(track_name, "_SingleStage")]] <-
    metrics_single %>% mutate(track = paste0(track_name, "_SingleStage")) %>% slice(1)

  common_feats <- names(df1)[names(df1) != TARGET]
  common_feats <- intersect(common_feats, names(train_ss))

  df1_s <- train_s %>% filter(.where == "df1") %>% select(-.where) %>% filter(!is.na(.data[[TARGET]]))
  df2_s <- train_s %>% filter(.where == "df2") %>% select(-.where)

  metrics_2stage <- run_two_stage(df1_s, df2_s, val_ss, x_ss, common_feats, TARGET,
                                  file.path(outdir, "two_stage"))
  summary_rows[[paste0(track_name, "_TwoStage")]] <-
    metrics_2stage %>% mutate(track = paste0(track_name, "_TwoStage"))
}

# -------------------------
# Cross-track summary
# -------------------------
summary_tbl <- bind_rows(summary_rows) %>% select(track, RMSE, MAE, OSR2) %>% arrange(desc(OSR2))
ensure_dir(RESULTS_DIR)
write.csv(summary_tbl, file.path(RESULTS_DIR, "summary_all_tracks_R.csv"), row.names = FALSE)
print(summary_tbl)

cat("\nAll tracks complete. See the results directory for outputs.\n")
