import pandas as pd
import numpy as np

class BollingerBandSignalGenerator:
    """
    Generates signals based on Bollinger Bands.
    BUY (1) when price is near or below lower band (BB_PctB < 0.2).
    SELL (-1) when price is near or above upper band (BB_PctB > 0.8).
    """
    def __init__(self, pct_b_col="BB_PctB", oversold=0.2, overbought=0.8):
        self.pct_b_col = pct_b_col
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, df):
        """
        Generates trading signals.
        Returns:
            signals (pd.Series): 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        signals = pd.Series(0, index=df.index)
        pct_b = df[self.pct_b_col]
        
        signals[pct_b < self.oversold] = 1
        signals[pct_b > self.overbought] = -1
        
        return signals
