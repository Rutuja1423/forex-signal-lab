import numpy as np

class ForexPositionSizer:
    """
    Computes professional position sizing for Forex trades.
    Supports:
    - Kelly Criterion / Half-Kelly
    - ATR-based (Volatility-Adjusted) sizing
    - Maximum single-pair exposure limits (15%)
    """
    def __init__(self, max_exposure_pct=0.15, lot_size=100000):
        self.max_exposure_pct = max_exposure_pct
        self.lot_size = lot_size

    def calculate_kelly_fraction(self, win_rate, avg_win_pips, avg_loss_pips):
        """
        Calculates the standard Kelly Criterion fraction.
        Kelly % = WinRate - (1 - WinRate) / (AvgWin / AvgLoss)
        """
        if avg_loss_pips == 0:
            return 0.0
            
        win_rate_frac = win_rate if win_rate <= 1.0 else win_rate / 100.0
        odds = avg_win_pips / avg_loss_pips
        
        if odds == 0:
            return 0.0
            
        kelly = win_rate_frac - (1.0 - win_rate_frac) / odds
        return max(0.0, kelly) # Never return negative (no leverage/short side sizing on negative expectancy)

    def size_by_atr(self, capital, atr_pips, pip_value, risk_pct=0.01):
        """
        ATR-based sizing:
        Risk amount = Capital * risk_pct (e.g. 1%)
        ATR stop distance = atr_pips
        Pip value = USD value per pip per standard lot
        Size in Lots = Risk Amount / (ATR Stop Distance * Pip Value)
        """
        if atr_pips <= 0 or pip_value <= 0:
            return 0.1 # Default minimum lots
            
        risk_amount = capital * risk_pct
        lot_size_units = risk_amount / (atr_pips * pip_value)
        
        # Apply maximum single-pair exposure limit (15% of capital)
        # Exposure = Lot Size * Standard Lot Size (100,000) * exchange_rate.
        # For simplification, we limit the capital allocated to this trade directly.
        max_lot_limit = (capital * self.max_exposure_pct) / self.lot_size
        final_lots = min(lot_size_units, max_lot_limit)
        
        return max(0.01, round(final_lots, 2))

    def get_half_kelly_lots(self, capital, win_rate, avg_win_pips, avg_loss_pips):
        """
        Returns the lot size based on conservative Half-Kelly sizing.
        """
        kelly_frac = self.calculate_kelly_fraction(win_rate, avg_win_pips, avg_loss_pips)
        half_kelly = 0.5 * kelly_frac
        
        # Allocate half-kelly fraction of capital to trade
        # Size in Lots = (Capital * half_kelly) / Standard Lot Size (100,000)
        lots = (capital * half_kelly) / self.lot_size
        
        # Cap at 15% single-pair limit
        max_lot_limit = (capital * self.max_exposure_pct) / self.lot_size
        final_lots = min(lots, max_lot_limit)
        
        return max(0.01, round(final_lots, 2))

if __name__ == "__main__":
    sizer = ForexPositionSizer()
    kelly_f = sizer.calculate_kelly_fraction(win_rate=0.55, avg_win_pips=25.0, avg_loss_pips=20.0)
    print(f"Kelly Fraction (55% Win, 25 Win Pips, 20 Loss Pips): {kelly_f * 100:.2f}%")
    print(f"Conservative Half-Kelly Lots on $100k capital: {sizer.get_half_kelly_lots(100000, 0.55, 25.0, 20.0)} lots")
    
    # ATR sizing: ATR is 15 pips, EUR/USD pip value is $10
    atr_lots = sizer.size_by_atr(capital=100000, atr_pips=15.0, pip_value=10.0, risk_pct=0.01)
    print(f"ATR Volatility-Sized Lots (ATR 15 pips, 1% Risk, EUR/USD): {atr_lots} lots")
