import os
import pandas as pd
import numpy as np

def get_ml_features():
    """
    Returns the list of column names used as features for training.
    """
    return [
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
    ]

def prepare_data(file_path, feature_cols, target_horizon=5):
    """
    Loads feature file, creates the target label, handles NaNs, and splits.
    Target labels:
        1: BUY (future return > 0.5 * ATR)
        2: SELL (future return < -0.5 * ATR)
        0: HOLD (otherwise)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    df = pd.read_csv(file_path)
    
    # Sort per pair to calculate future returns correctly
    processed_groups = []
    for pair_id, group in df.groupby("PairID"):
        group = group.sort_values("DateTime").reset_index(drop=True)
        
        # Calculate future returns over target_horizon
        future_close = group["Close"].shift(-target_horizon)
        future_return = (future_close - group["Close"]) / group["Close"]
        
        # Volatility-based threshold using ATR
        threshold = 0.5 * group["ATR_14"] / group["Close"]
        
        # Create labels
        label = pd.Series(0, index=group.index)
        label[future_return > threshold] = 1
        label[future_return < -threshold] = 2
        
        # Drop rows at the end where future returns cannot be calculated
        group["Target"] = label
        group = group.iloc[:-target_horizon]
        processed_groups.append(group)
        
    combined_df = pd.concat(processed_groups, ignore_index=True)
    
    # Drop rows with NaN in features
    combined_df = combined_df.dropna(subset=feature_cols + ["Target"])
    
    X = combined_df[feature_cols]
    y = combined_df["Target"].astype(int)
    
    return X, y, combined_df
