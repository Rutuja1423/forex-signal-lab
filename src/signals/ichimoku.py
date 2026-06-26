import pandas as pd
import numpy as np

class IchimokuSignalGenerator:
    """
    Generates signals based on the Ichimoku Cloud.
    BUY (1) when Tenkan-sen crosses above Kijun-sen AND price is above the cloud.
    SELL (-1) when Tenkan-sen crosses below Kijun-sen AND price is below the cloud.
    """
    def __init__(self, tenkan_col="Ichimoku_Tenkan", kijun_col="Ichimoku_Kijun", 
                 senkou_a_col="Ichimoku_Senkou_A", senkou_b_col="Ichimoku_Senkou_B"):
        self.tenkan_col = tenkan_col
        self.kijun_col = kijun_col
        self.senkou_a_col = senkou_a_col
        self.senkou_b_col = senkou_b_col

    def generate_signals(self, df):
        """
        Generates trading signals.
        Returns:
            signals (pd.Series): 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        signals = pd.Series(0, index=df.index)
        
        tenkan = df[self.tenkan_col]
        kijun = df[self.kijun_col]
        senkou_a = df[self.senkou_a_col]
        senkou_b = df[self.senkou_b_col]
        close = df["Close"]
        
        # Cloud boundaries
        cloud_max = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_min = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        
        # Tenkan crosses above Kijun (BUY trigger)
        tk_bullish_cross = (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        # Tenkan crosses below Kijun (SELL trigger)
        tk_bearish_cross = (tenkan < kijun) & (tenkan.shift(1) >= kijun.shift(1))
        
        # Confirmation filters (price above/below cloud)
        buy_cond = tk_bullish_cross & (close > cloud_max)
        sell_cond = tk_bearish_cross & (close < cloud_min)
        
        signals[buy_cond] = 1
        signals[sell_cond] = -1
        
        return signals
