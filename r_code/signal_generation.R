# signal_generation.R
# Replicates signal generation in R using tidyverse, quantmod, and TTR

library(tidyverse)
library(TTR)

# Load full processed data
data_path <- "data/processed/full_cleaned_data.csv"

if (!file.exists(data_path)) {
  stop("Processed data not found! Please run python data pipeline first.")
}

df <- read_csv(data_path, col_types = cols())

print(paste("Loaded", nrow(df), "rows from cleaned forex price data."))

# 1. Technical Indicators Calculation in R
calculate_indicators <- function(df_pair) {
  df_pair <- df_pair %>% arrange(DateTime)
  
  # Moving Averages
  df_pair$SMA_10 <- SMA(df_pair$Close, n = 10)
  df_pair$SMA_50 <- SMA(df_pair$Close, n = 50)
  
  # RSI
  df_pair$RSI_14 <- RSI(df_pair$Close, n = 14)
  
  # MACD
  macd_obj <- MACD(df_pair$Close, nFast = 12, nSlow = 26, nSig = 9, maType = "EMA")
  df_pair$MACD <- macd_obj[, 1]
  df_pair$MACD_Signal <- macd_obj[, 2]
  df_pair$MACD_Hist <- df_pair$MACD - df_pair$MACD_Signal
  
  # Bollinger Bands
  bb_obj <- BBands(df_pair$Close, n = 20, sd = 2)
  df_pair$BB_PctB <- (df_pair$Close - bb_obj[, 1]) / (bb_obj[, 3] - bb_obj[, 1])
  
  # Ichimoku Cloud (approximation)
  # Tenkan = (9-period high + 9-period low)/2
  # Kijun = (26-period high + 26-period low)/2
  # Senkou A = (Tenkan + Kijun)/2 shifted 26 periods forward
  # Senkou B = (52-period high + 52-period low)/2 shifted 26 periods forward
  roll_high <- function(x, n) zoo::rollmax(x, n, fill = NA, align = "right")
  roll_low <- function(x, n) -zoo::rollmax(-x, n, fill = NA, align = "right")
  
  tenkan <- (roll_high(df_pair$High, 9) + roll_low(df_pair$Low, 9)) / 2
  kijun <- (roll_high(df_pair$High, 26) + roll_low(df_pair$Low, 26)) / 2
  
  df_pair$Ichimoku_Tenkan <- tenkan
  df_pair$Ichimoku_Kijun <- kijun
  df_pair$Ichimoku_Senkou_A <- lag((tenkan + kijun) / 2, 26)
  df_pair$Ichimoku_Senkou_B <- lag((roll_high(df_pair$High, 52) + roll_low(df_pair$Low, 52)) / 2, 26)
  
  return(df_pair)
}

# 2. Individual Signal Generation in R
generate_signals <- function(df) {
  # Initialize signals
  df$Signal_MA <- 0
  df$Signal_RSI <- 0
  df$Signal_MACD <- 0
  df$Signal_BB <- 0
  df$Signal_Ichimoku <- 0
  
  # MA Crossover: Short > Long (1), Short < Long (-1)
  df <- df %>% mutate(
    Signal_MA = case_when(
      SMA_10 > SMA_50 & lag(SMA_10) <= lag(SMA_50) ~ 1,
      SMA_10 < SMA_50 & lag(SMA_10) >= lag(SMA_50) ~ -1,
      TRUE ~ 0
    )
  )
  
  # RSI Overbought/Oversold
  df <- df %>% mutate(
    Signal_RSI = case_when(
      RSI_14 < 30 ~ 1,
      RSI_14 > 70 ~ -1,
      TRUE ~ 0
    )
  )
  
  # MACD Histogram direction / crossover
  df <- df %>% mutate(
    Signal_MACD = case_when(
      MACD > MACD_Signal & lag(MACD) <= lag(MACD_Signal) ~ 1,
      MACD < MACD_Signal & lag(MACD) >= lag(MACD_Signal) ~ -1,
      TRUE ~ 0
    )
  )
  
  # Bollinger Bands %B limits
  df <- df %>% mutate(
    Signal_BB = case_when(
      BB_PctB < 0 ~ 1,
      BB_PctB > 1 ~ -1,
      TRUE ~ 0
    )
  )
  
  # Ichimoku Cloud crossovers
  df <- df %>% mutate(
    Signal_Ichimoku = case_when(
      Ichimoku_Tenkan > Ichimoku_Kijun & Close > pmax(Ichimoku_Senkou_A, Ichimoku_Senkou_B) ~ 1,
      Ichimoku_Tenkan < Ichimoku_Kijun & Close < pmin(Ichimoku_Senkou_A, Ichimoku_Senkou_B) ~ -1,
      TRUE ~ 0
    )
  )
  
  # 3. Composite Signal Voting
  weights <- c(MA = 0.25, RSI = 0.20, MACD = 0.20, BB = 0.15, Ichimoku = 0.20)
  
  df$Composite_Score <- (
    df$Signal_MA * weights["MA"] +
    df$Signal_RSI * weights["RSI"] +
    df$Signal_MACD * weights["MACD"] +
    df$Signal_BB * weights["BB"] +
    df$Signal_Ichimoku * weights["Ichimoku"]
  )
  
  df <- df %>% mutate(
    SignalType = case_when(
      Composite_Score >= 0.45 ~ "STRONG_BUY",
      Composite_Score >= 0.15 & Composite_Score < 0.45 ~ "BUY",
      Composite_Score > -0.15 & Composite_Score < 0.15 ~ "HOLD",
      Composite_Score > -0.45 & Composite_Score <= -0.15 ~ "SELL",
      Composite_Score <= -0.45 ~ "STRONG_SELL",
      TRUE ~ "HOLD"
    )
  )
  
  return(df)
}

# Run pipeline per pair
processed_pairs <- list()
for (id in unique(df$PairID)) {
  pair_df <- df %>% filter(PairID == id)
  pair_name <- pair_df$PairName[1]
  print(paste("Processing R signals for pair:", pair_name))
  
  pair_df <- calculate_indicators(pair_df)
  pair_df <- generate_signals(pair_df)
  processed_pairs[[as.character(id)]] <- pair_df
}

r_signals_df <- bind_rows(processed_pairs)

# Output summary counts
print("Signals Distribution in R:")
print(table(r_signals_df$SignalType))

# Save R-generated signals
dir.create("r_code/output", showWarnings = FALSE)
write_csv(r_signals_df, "r_code/output/r_generated_signals.csv")
print("Saved R generated signals to r_code/output/r_generated_signals.csv")
