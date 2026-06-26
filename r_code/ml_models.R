# ml_models.R
# Replicates Machine Learning models (Random Forest and XGBoost) in R

library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)

# Helper function to prepare data and target labels
prepare_data_r <- function(file_path, target_horizon = 5) {
  if (!file.exists(file_path)) {
    stop(paste("File not found:", file_path))
  }
  
  df <- read_csv(file_path, col_types = cols())
  
  feature_cols <- c(
    "Return_1H", "Return_5H", "Return_10H", "Return_20H", "Return_60H",
    "SMA_10", "SMA_20", "SMA_50", "SMA_100", "SMA_200",
    "EMA_10", "EMA_20", "EMA_50", "EMA_100", "EMA_200",
    "Vol_5H", "Vol_10H", "Vol_20H", "Vol_60H", "ATR_14",
    "RSI_14", "MACD", "MACD_Signal", "MACD_Hist",
    "BB_PctB", "BB_Bandwidth",
    "Ichimoku_Tenkan", "Ichimoku_Kijun", "Ichimoku_Senkou_A", "Ichimoku_Senkou_B",
    "Volume_Ratio", "Volume_SMA_20",
    "Session_London", "Session_NY", "Session_Tokyo", "Session_Sydney", "Session_Overlap",
    "RealizedVol"
  )
  
  processed_groups <- list()
  unique_ids <- unique(df$PairID)
  
  for (id in unique_ids) {
    group <- df %>% filter(PairID == id) %>% arrange(DateTime)
    n <- nrow(group)
    
    if (n <= target_horizon) next
    
    # Calculate future close and returns
    future_close <- lead(group$Close, target_horizon)
    future_return <- (future_close - group$Close) / group$Close
    
    # Volatility-based threshold using ATR
    threshold <- 0.5 * group$ATR_14 / group$Close
    
    # Create labels: 0=HOLD, 1=BUY, 2=SELL
    target <- rep(0, n)
    target[future_return > threshold] <- 1
    target[future_return < -threshold] <- 2
    
    group$Target <- target
    # Drop rows at the end where target cannot be calculated
    group <- group[1:(n - target_horizon), ]
    processed_groups[[as.character(id)]] <- group
  }
  
  combined_df <- bind_rows(processed_groups)
  
  # Remove rows with NAs in features or target
  combined_df <- combined_df %>% drop_na(all_of(c(feature_cols, "Target")))
  
  return(list(
    X = combined_df[, feature_cols],
    y = as.factor(combined_df$Target),
    data = combined_df
  ))
}

print("Preparing R model training datasets...")
train_prep <- prepare_data_r("data/processed/features_train_data.csv")
test_prep <- prepare_data_r("data/processed/features_test_data.csv")

X_train <- as.matrix(train_prep$X)
y_train <- train_prep$y
X_test <- as.matrix(test_prep$X)
y_test <- test_prep$y

print(paste("Train set shape: X =", dim(X_train)[1], "x", dim(X_train)[2], ", y =", length(y_train)))
print(paste("Test set shape: X =", dim(X_test)[1], "x", dim(X_test)[2], ", y =", length(y_test)))

# ----------------------------------------------------
# 1. Random Forest Model
# ----------------------------------------------------
print("\nTraining Random Forest model in R...")
# For speed in training demonstration, we train on a subset if dataset is too large
train_idx_sub <- seq(1, nrow(X_train), length.out = min(10000, nrow(X_train)))
rf_model <- randomForest(
  x = X_train[train_idx_sub, ],
  y = y_train[train_idx_sub],
  ntree = 100,
  maxnodes = 64,
  importance = TRUE
)

rf_preds <- predict(rf_model, X_test)
rf_cm <- confusionMatrix(rf_preds, y_test)
print("\n--- R Random Forest Confusion Matrix ---")
print(rf_cm$table)
print(paste("R Random Forest Accuracy:", round(rf_cm$overall["Accuracy"], 4)))

# Feature Importance
print("\nTop 10 features in R Random Forest:")
rf_imp <- as.data.frame(importance(rf_model))
rf_imp$Feature <- rownames(rf_imp)
rf_imp <- rf_imp %>% arrange(desc(MeanDecreaseGini))
print(head(rf_imp[, c("Feature", "MeanDecreaseGini")], 10))

# ----------------------------------------------------
# 2. XGBoost Model
# ----------------------------------------------------
print("\nTraining XGBoost model in R...")
# Convert target to numeric 0, 1, 2 for XGBoost
y_train_num <- as.numeric(as.character(y_train))
y_test_num <- as.numeric(as.character(y_test))

dtrain <- xgb.DMatrix(data = X_train, label = y_train_num)
dtest <- xgb.DMatrix(data = X_test, label = y_test_num)

params <- list(
  objective = "multi:softprob",
  num_class = 3,
  eval_metric = "mlogloss",
  max_depth = 5,
  eta = 0.05,
  subsample = 0.8,
  colsample_bytree = 0.8
)

xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 150,
  watchlist = list(val = dtest, train = dtrain),
  print_every_n = 50,
  early_stopping_rounds = 20
)

# Predict probabilities
xgb_probs <- predict(xgb_model, dtest)
xgb_probs_mat <- matrix(xgb_probs, ncol = 3, byrow = TRUE)
xgb_preds <- max.col(xgb_probs_mat) - 1

xgb_cm <- confusionMatrix(as.factor(xgb_preds), as.factor(y_test_num))
print("\n--- R XGBoost Confusion Matrix ---")
print(xgb_cm$table)
print(paste("R XGBoost Accuracy:", round(xgb_cm$overall["Accuracy"], 4)))

# Save R model output summary
dir.create("r_code/output", showWarnings = FALSE)
sink("r_code/output/model_results_r.txt")
cat("=== R ML MODELS RUN RESULTS ===\n\n")
cat("Random Forest Accuracy: ", round(rf_cm$overall["Accuracy"], 4), "\n")
cat("XGBoost Accuracy: ", round(xgb_cm$overall["Accuracy"], 4), "\n\n")
cat("--- Random Forest Confusion Matrix ---\n")
print(rf_cm$table)
cat("\n--- XGBoost Confusion Matrix ---\n")
print(xgb_cm$table)
sink()
print("\nSaved R model summaries to r_code/output/model_results_r.txt")
