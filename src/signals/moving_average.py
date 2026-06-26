import pandas as pd
import numpy as np

class MovingAverageSignalGenerator:
    """
    Generates signals based on Moving Average Crossover (default SMA 10 and SMA 50).
    BUY when Short MA crosses above Long MA.
    SELL when Short MA crosses below Long MA.
    """
    def __init__(self, short_col="SMA_10", long_col="SMA_50"):
        self.short_col = short_col
        self.long_col = long_col

    def generate_signals(self, df):
        """
        Generates trading signals.
        Returns:
            signals (pd.Series): 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        signals = pd.Series(0, index=df.index)
        
        # Check crossover
        short_ma = df[self.short_col]
        long_ma = df[self.long_col]
        
        # Crossover BUY: short > long now and short <= long yesterday
        buy_cond = (short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))
        # Crossover SELL: short < long now and short >= long yesterday
        sell_cond = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        
        signals[buy_cond] = 1
        signals[sell_cond] = -1
        
        return signals
