import pandas as pd
import numpy as np

class RSISignalGenerator:
    """
    Generates signals based on RSI (Relative Strength Index).
    BUY (1) when RSI is below oversold threshold (default 30).
    SELL (-1) when RSI is above overbought threshold (default 70).
    """
    def __init__(self, rsi_col="RSI_14", oversold=30, overbought=70):
        self.rsi_col = rsi_col
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, df):
        """
        Generates trading signals.
        Returns:
            signals (pd.Series): 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        signals = pd.Series(0, index=df.index)
        rsi = df[self.rsi_col]
        
        signals[rsi < self.oversold] = 1
        signals[rsi > self.overbought] = -1
        
        return signals
