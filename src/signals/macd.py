import pandas as pd
import numpy as np

class MACDSignalGenerator:
    """
    Generates signals based on MACD (Moving Average Convergence Divergence) crossovers.
    Crossover Mode:
      BUY (1) when MACD line crosses above MACD Signal line (Hist crosses above 0).
      SELL (-1) when MACD line crosses below MACD Signal line (Hist crosses below 0).
    State Mode:
      BUY (1) when Hist > 0.
      SELL (-1) when Hist < 0.
    """
    def __init__(self, hist_col="MACD_Hist", crossover=True):
        self.hist_col = hist_col
        self.crossover = crossover

    def generate_signals(self, df):
        """
        Generates trading signals.
        Returns:
            signals (pd.Series): 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        signals = pd.Series(0, index=df.index)
        hist = df[self.hist_col]
        
        if self.crossover:
            # Crossover BUY: hist > 0 now and hist <= 0 yesterday
            buy_cond = (hist > 0) & (hist.shift(1) <= 0)
            # Crossover SELL: hist < 0 now and hist >= 0 yesterday
            sell_cond = (hist < 0) & (hist.shift(1) >= 0)
            
            signals[buy_cond] = 1
            signals[sell_cond] = -1
        else:
            signals[hist > 0] = 1
            signals[hist < 0] = -1
            
        return signals
