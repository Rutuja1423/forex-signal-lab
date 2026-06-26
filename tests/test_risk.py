import pytest
import os
import pandas as pd
import numpy as np
from src.risk.var_calculator import ForexVarCalculator
from src.risk.position_sizing import ForexPositionSizer
from src.risk.performance_attribution import ForexPerformanceAttributor

def test_var_calculator():
    calc = ForexVarCalculator(confidence=0.95)
    
    # 1. Test parametric VaR
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.005, 1000)
    
    p_var, p_cvar = calc.calculate_parametric_var(returns)
    assert p_var < 0, "VaR should represent a loss (negative return)"
    assert p_cvar < p_var, "CVaR should be a larger loss than VaR"
    
    # 2. Test historical VaR
    h_var, h_cvar = calc.calculate_historical_var(returns)
    assert h_var < 0
    assert h_cvar < h_var
    
    # 3. Test MC scenarios VaR
    # Create temporary scenarios file
    os.makedirs("data", exist_ok=True)
    mock_scenarios = pd.DataFrame({
        "PortfolioPnL": np.random.normal(0, 500, 100)
    })
    mock_scenarios.to_csv("data/mc_scenarios.csv", index=False)
    
    mc_var, mc_cvar, pnl = calc.calculate_monte_carlo_var_from_scenarios("data/mc_scenarios.csv")
    assert mc_var < 0
    assert mc_cvar < mc_var
    assert len(pnl) == 100

def test_position_sizer():
    sizer = ForexPositionSizer()
    
    # 1. Kelly fraction
    # 55% Win rate, 2:1 Reward to Risk -> Kelly = 0.55 - (0.45 / 2) = 0.55 - 0.225 = 0.325 (32.5%)
    kelly_frac = sizer.calculate_kelly_fraction(win_rate=0.55, avg_win_pips=20.0, avg_loss_pips=10.0)
    assert kelly_frac == pytest.approx(0.325)
    
    # Negative expectancy -> Kelly should be 0
    kelly_neg = sizer.calculate_kelly_fraction(win_rate=0.30, avg_win_pips=10.0, avg_loss_pips=20.0)
    assert kelly_neg == 0.0
    
    # 2. ATR position sizing
    # Capital: 100k, ATR: 20 pips, Pip value: 10, Risk: 1% ($1,000)
    # Size = 1000 / (20 * 10) = 5 lots.
    # Max exposure cap = 100k * 0.15 = 15k -> 15k / 100k = 0.15 lots?
    # Wait, in the position_sizing code:
    # max_lot_limit = (capital * self.max_exposure_pct) / self.lot_size = (100000 * 0.15) / 100000 = 0.15 lots.
    # Wait, size_by_atr returns min(5.0, 0.15) = 0.15 lots.
    lots = sizer.size_by_atr(capital=100000.0, atr_pips=20.0, pip_value=10.0, risk_pct=0.01)
    assert lots == 0.15

    # If we disable max exposure cap or set limit high (e.g. 500%)
    sizer_high = ForexPositionSizer(max_exposure_pct=5.0)
    lots_high = sizer_high.size_by_atr(capital=100000.0, atr_pips=20.0, pip_value=10.0, risk_pct=0.01)
    assert lots_high == pytest.approx(5.0)

def test_performance_attribution():
    # Create mock trade log
    os.makedirs("data", exist_ok=True)
    trades = pd.DataFrame({
        "TradeID": [1, 2, 3, 4, 5],
        "PairID": [1, 2, 3, 1, 5],
        "PairName": ["EUR/USD", "USD/JPY", "GBP/USD", "EUR/USD", "USD/INR"],
        "StrategyName": ["Composite", "MA_Cross", "RL_PPO", "Composite", "ML_RF"],
        "SignalType": ["BUY", "SELL", "BUY", "SELL", "BUY"],
        "Direction": ["LONG", "SHORT", "LONG", "SHORT", "LONG"],
        "EntryPrice": [1.10, 150.0, 1.25, 1.11, 83.0],
        "ExitPrice": [1.11, 149.0, 1.26, 1.10, 83.5],
        "EntryDateTime": ["2026-01-01 10:00:00"] * 5,
        "ExitDateTime": ["2026-01-02 12:00:00"] * 5,
        "PositionSize": [100000] * 5,
        "PnL": [1000.0, 1000.0, 1000.0, -1000.0, 500.0],
        "PnL_Pips": [100.0, 100.0, 100.0, -100.0, 50.0],
        "HoldingDays": [1.08] * 5,
        "Commission": [7.0] * 5,
        "IsOpen": [False] * 5
    })
    trades.to_csv("data/trade_log.csv", index=False)
    
    # Run performance attribution
    attributor = ForexPerformanceAttributor(trade_log_path="data/trade_log.csv")
    attributor.analyze_attribution(output_dir="visualizations")
    
    assert os.path.exists("visualizations/attribution_by_pair.csv")
    assert os.path.exists("visualizations/attribution_by_strategy.csv")
    assert os.path.exists("visualizations/attribution_by_session.csv")
    assert os.path.exists("visualizations/attribution_by_regime.csv")
    
    # Read and verify
    pair_df = pd.read_csv("visualizations/attribution_by_pair.csv")
    assert "PairName" in pair_df.columns
    assert "Total_PnL" in pair_df.columns
