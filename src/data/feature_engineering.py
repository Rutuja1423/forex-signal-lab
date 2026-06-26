import os
import pandas as pd
import numpy as np

class ForexFeatureEngineer:
    """
    Computes 30+ technical indicators and features from raw OHLCV + Spread Forex data.
    Ensures correct calculations per currency pair.
    """
    def __init__(self, input_dir="data/processed", output_dir="data/processed"):
        self.input_dir = input_dir
        self.output_dir = output_dir

    def calculate_indicators(self, df):
        """
        Calculates all indicators for a single currency pair's DataFrame.
        """
        # Sort by DateTime to be absolutely sure of order
        df = df.sort_values("DateTime").reset_index(drop=True)
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]
        
        # 1. Momentum / Returns
        df["Return_1H"] = close.pct_change(1)
        df["Return_5H"] = close.pct_change(5)
        df["Return_10H"] = close.pct_change(10)
        df["Return_20H"] = close.pct_change(20)
        df["Return_60H"] = close.pct_change(60)
        
        # 2. Simple Moving Averages (SMA)
        df["SMA_10"] = close.rolling(10).mean()
        df["SMA_20"] = close.rolling(20).mean()
        df["SMA_50"] = close.rolling(50).mean()
        df["SMA_100"] = close.rolling(100).mean()
        df["SMA_200"] = close.rolling(200).mean()
        
        # 3. Exponential Moving Averages (EMA)
        df["EMA_10"] = close.ewm(span=10, adjust=False).mean()
        df["EMA_20"] = close.ewm(span=20, adjust=False).mean()
        df["EMA_50"] = close.ewm(span=50, adjust=False).mean()
        df["EMA_100"] = close.ewm(span=100, adjust=False).mean()
        df["EMA_200"] = close.ewm(span=200, adjust=False).mean()
        
        # 4. Volatility features (Rolling standard deviation of returns, annualized)
        # 24 hours * 252 trading days = 6048 hours/year
        scale = np.sqrt(6048)
        df["Vol_5H"] = df["Return_1H"].rolling(5).std() * scale
        df["Vol_10H"] = df["Return_1H"].rolling(10).std() * scale
        df["Vol_20H"] = df["Return_1H"].rolling(20).std() * scale
        df["Vol_60H"] = df["Return_1H"].rolling(60).std() * scale
        
        # 5. Average True Range (ATR) - 14 period
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["ATR_14"] = tr.rolling(14).mean()  # Simple SMA of TR
        
        # 6. Relative Strength Index (RSI) - 14 period
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        # Wilder's smoothing
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        
        # We smoothed gains and losses using Wilder's formula
        for i in range(14, len(df)):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * 13 + gain.iloc[i]) / 14
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * 13 + loss.iloc[i]) / 14
            
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI_14"] = 100 - (100 / (1 + rs))
        df["RSI_14"] = df["RSI_14"].fillna(50)  # Neutral fill
        
        # 7. MACD (12, 26, 9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema_12 - ema_26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
        
        # 8. Bollinger Bands (20, 2)
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df["BB_Upper"] = bb_middle + 2 * bb_std
        df["BB_Lower"] = bb_middle - 2 * bb_std
        df["BB_Middle"] = bb_middle
        # %B: Close relative to bands
        df["BB_PctB"] = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
        df["BB_PctB"] = df["BB_PctB"].fillna(0.5)
        # Bandwidth
        df["BB_Bandwidth"] = (df["BB_Upper"] - df["BB_Lower"]) / bb_middle
        df["BB_Bandwidth"] = df["BB_Bandwidth"].fillna(0)
        
        # 9. Ichimoku Cloud
        # Tenkan-sen (Conversion Line): (9-period high + 9-period low)/2
        high_9 = high.rolling(9).max()
        low_9 = low.rolling(9).min()
        df["Ichimoku_Tenkan"] = (high_9 + low_9) / 2
        
        # Kijun-sen (Base Line): (26-period high + 26-period low)/2
        high_26 = high.rolling(26).max()
        low_26 = low.rolling(26).min()
        df["Ichimoku_Kijun"] = (high_26 + low_26) / 2
        
        # Senkou Span A (Leading Span A): (Tenkan-sen + Kijun-sen)/2, plotted 26 periods ahead
        df["Ichimoku_Senkou_A"] = ((df["Ichimoku_Tenkan"] + df["Ichimoku_Kijun"]) / 2).shift(26)
        
        # Senkou Span B (Leading Span B): (52-period high + 52-period low)/2, plotted 26 periods ahead
        high_52 = high.rolling(52).max()
        low_52 = low.rolling(52).min()
        df["Ichimoku_Senkou_B"] = ((high_52 + low_52) / 2).shift(26)
        
        # Chikou Span (Lagging Span): Close plotted 26 periods behind
        df["Ichimoku_Chikou"] = close.shift(-26)
        
        # Fill NaNs for Ichimoku
        df["Ichimoku_Tenkan"] = df["Ichimoku_Tenkan"].bfill()
        df["Ichimoku_Kijun"] = df["Ichimoku_Kijun"].bfill()
        df["Ichimoku_Senkou_A"] = df["Ichimoku_Senkou_A"].bfill()
        df["Ichimoku_Senkou_B"] = df["Ichimoku_Senkou_B"].bfill()
        df["Ichimoku_Chikou"] = df["Ichimoku_Chikou"].ffill() # backward fill or forward fill
        
        # 10. Volume Features
        df["Volume_SMA_20"] = volume.rolling(20).mean()
        df["Volume_Ratio"] = volume / df["Volume_SMA_20"].replace(0, np.nan)
        df["Volume_Ratio"] = df["Volume_Ratio"].fillna(1.0)
        
        # 11. Session Indicators (UTC hours)
        # Parse hour of DateTime
        hours = df["DateTime"].dt.hour
        df["Session_London"] = ((hours >= 7) & (hours < 16)).astype(int)
        df["Session_NY"] = ((hours >= 13) & (hours < 21)).astype(int)
        df["Session_Tokyo"] = ((hours >= 0) & (hours < 9)).astype(int)
        df["Session_Sydney"] = ((hours >= 22) | (hours < 7)).astype(int)
        df["Session_Overlap"] = ((hours >= 13) & (hours < 16)).astype(int) # London-NY overlap
        
        # 12. Volatility Regimes (lookback = 60 hours)
        df["RealizedVol"] = df["Return_1H"].rolling(60).std() * scale
        
        # Define regime thresholds
        conditions = [
            df["RealizedVol"] < 0.06,
            (df["RealizedVol"] >= 0.06) & (df["RealizedVol"] < 0.12),
            (df["RealizedVol"] >= 0.12) & (df["RealizedVol"] < 0.20),
            df["RealizedVol"] >= 0.20
        ]
        regimes = ["LOW_VOL", "NORMAL", "HIGH_VOL", "CRISIS"]
        df["Regime"] = np.select(conditions, regimes, default="NORMAL")
        
        return df

    def process_all_files(self):
        """
        Applies feature engineering to train, validation, and test sets.
        """
        for filename in ["train_data.csv", "val_data.csv", "test_data.csv", "full_cleaned_data.csv"]:
            file_path = os.path.join(self.input_dir, filename)
            if not os.path.exists(file_path):
                print(f"Skipping {filename}: not found.")
                continue
            
            print(f"Engineering features for {filename}...")
            df = pd.read_csv(file_path)
            df["DateTime"] = pd.to_datetime(df["DateTime"], utc=True)
            
            # Apply indicators per currency pair
            processed_pairs = []
            for pair_id, group in df.groupby("PairID"):
                pair_name = group["PairName"].iloc[0]
                print(f"  Calculating features for {pair_name}...")
                processed_group = self.calculate_indicators(group)
                processed_pairs.append(processed_group)
                
            processed_df = pd.concat(processed_pairs, ignore_index=True)
            
            # Remove any initial rows that have NaNs due to rolling windows (e.g. SMA_200)
            # To avoid dropping too much data, we can just fill NaNs with forward/backward fill,
            # or keep them. Let's forward-fill then backward-fill.
            processed_df = processed_df.sort_values(["PairID", "DateTime"]).reset_index(drop=True)
            processed_df = processed_df.groupby("PairID", group_keys=False).apply(lambda x: x.ffill().bfill())
            
            # Save to output file
            output_path = os.path.join(self.output_dir, f"features_{filename}")
            processed_df.to_csv(output_path, index=False)
            print(f"Saved features to {output_path} (Shape: {processed_df.shape})")

if __name__ == "__main__":
    engineer = ForexFeatureEngineer()
    engineer.process_all_files()
