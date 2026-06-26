import pandas as pd
import numpy as np
from src.signals.moving_average import MovingAverageSignalGenerator
from src.signals.rsi import RSISignalGenerator
from src.signals.macd import MACDSignalGenerator
from src.signals.bollinger import BollingerBandSignalGenerator
from src.signals.ichimoku import IchimokuSignalGenerator

class CompositeSignalEngine:
    """
    Combines five indicators using a weighted voting system:
    - Moving Average Crossover (25%)
    - RSI (20%)
    - MACD (20%)
    - Bollinger Bands (15%)
    - Ichimoku Cloud (20%)
    
    Categorizes the resulting score into:
    - STRONG_BUY (score >= 0.45)
    - BUY (0.15 <= score < 0.45)
    - HOLD (-0.15 < score < 0.15)
    - SELL (-0.45 < score <= -0.15)
    - STRONG_SELL (score <= -0.45)
    """
    def __init__(self, weights=None):
        if weights is None:
            self.weights = {
                "MA": 0.25,
                "RSI": 0.20,
                "MACD": 0.20,
                "BB": 0.15,
                "Ichimoku": 0.20
            }
        else:
            self.weights = weights
            
        # Initialize generators
        self.ma_gen = MovingAverageSignalGenerator()
        self.rsi_gen = RSISignalGenerator()
        self.macd_gen = MACDSignalGenerator(crossover=False) # Use state mode to have continuous signal state
        self.bb_gen = BollingerBandSignalGenerator()
        self.ichimoku_gen = IchimokuSignalGenerator()

    def generate_composite_signals(self, df):
        """
        Calculates individual signals, weights them, and outputs composite signals.
        Returns:
            result_df (pd.DataFrame): DataFrame with columns for individual signals,
                                      composite score, and composite label.
        """
        # Generate individual signals
        ma_signals = self.ma_gen.generate_signals(df)
        rsi_signals = self.rsi_gen.generate_signals(df)
        macd_signals = self.macd_gen.generate_signals(df)
        bb_signals = self.bb_gen.generate_signals(df)
        ichimoku_signals = self.ichimoku_gen.generate_signals(df)
        
        # Calculate score
        score = (
            self.weights["MA"] * ma_signals +
            self.weights["RSI"] * rsi_signals +
            self.weights["MACD"] * macd_signals +
            self.weights["BB"] * bb_signals +
            self.weights["Ichimoku"] * ichimoku_signals
        )
        
        # Categorize
        conditions = [
            score >= 0.45,
            (score >= 0.15) & (score < 0.45),
            (score > -0.15) & (score < 0.15),
            (score > -0.45) & (score <= -0.15),
            score <= -0.45
        ]
        labels = ["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]
        numeric = [2, 1, 0, -1, -2]
        
        composite_label = np.select(conditions, labels, default="HOLD")
        composite_num = np.select(conditions, numeric, default=0)
        
        # Create output df
        res = pd.DataFrame({
            "DateTime": df["DateTime"],
            "PairName": df["PairName"],
            "Signal_MA": ma_signals,
            "Signal_RSI": rsi_signals,
            "Signal_MACD": macd_signals,
            "Signal_BB": bb_signals,
            "Signal_Ichimoku": ichimoku_signals,
            "Composite_Score": score,
            "SignalType": composite_label,
            "Signal_Numeric": composite_num
        }, index=df.index)
        
        return res

if __name__ == "__main__":
    # Test on full cleaned features data
    import os
    features_path = "data/processed/features_full_cleaned_data.csv"
    if os.path.exists(features_path):
        df = pd.read_csv(features_path)
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        
        engine = CompositeSignalEngine()
        results = []
        for pair_id, group in df.groupby("PairID"):
            res = engine.generate_composite_signals(group)
            results.append(res)
        
        final_signals = pd.concat(results, ignore_index=True)
        print("Composite signals generated. Distribution:")
        print(final_signals["SignalType"].value_counts())
        
        # Save placeholder signals to powerbi
        os.makedirs("powerbi/data_model", exist_ok=True)
        # Add SignalID and PairID/StrategyID
        # Let's map StrategyID to 7 (Composite)
        final_signals["StrategyID"] = 7
        pair_map = {"EUR/USD": 1, "USD/JPY": 2, "GBP/USD": 3, "AUD/USD": 4, "USD/INR": 5}
        final_signals["PairID"] = final_signals["PairName"].map(pair_map)
        final_signals["DateTimeKey"] = final_signals["DateTime"].dt.strftime("%Y%m%d%H").astype(int)
        
        # Filter where signal is not HOLD
        sig_fact = final_signals[final_signals["SignalType"] != "HOLD"].copy()
        sig_fact["SignalID"] = range(1, len(sig_fact) + 1)
        sig_fact["Confidence"] = sig_fact["Composite_Score"].abs().round(2)
        
        sig_fact_cols = ["SignalID", "DateTimeKey", "PairID", "StrategyID", "SignalType", "Confidence"]
        sig_fact[sig_fact_cols].to_csv("powerbi/data_model/fact_signals.csv", index=False)
        print(f"Saved {len(sig_fact)} non-hold composite signals to powerbi/data_model/fact_signals.csv")
