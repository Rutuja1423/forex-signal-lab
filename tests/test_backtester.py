import pytest
import pandas as pd
import numpy as np
from src.backtesting.backtester import ForexBacktester
from src.backtesting.metrics import BacktestMetricsCalculator

def test_backtester_execution():
    # 1. Create mock prices dataframe
    times = pd.date_range(start="2026-01-01 00:00:00", periods=5, freq="H")
    prices_data = {
        "DateTime": times,
        "PairName": ["EUR/USD"] * 5,
        "Open": [1.1000, 1.1010, 1.1020, 1.1015, 1.1030],
        "High": [1.1015, 1.1025, 1.1030, 1.1025, 1.1040],
        "Low": [1.0995, 1.1005, 1.1010, 1.1010, 1.1025],
        "Close": [1.1005, 1.1020, 1.1015, 1.1025, 1.1035],
        "Spread": [1.0] * 5, # 1 pip spread
        "ATR_14": [0.0010] * 5
    }
    df_prices = pd.DataFrame(prices_data)

    # 2. Create mock signals dataframe
    signals_data = {
        "DateTime": times,
        "PairName": ["EUR/USD"] * 5,
        "SignalType": ["BUY", "HOLD", "SELL", "HOLD", "HOLD"]
    }
    df_signals = pd.DataFrame(signals_data)

    # Run backtest
    backtester = ForexBacktester(initial_capital=100000.0, lot_size=100000)
    trades, equity = backtester.run_backtest(df_prices, df_signals, strategy_name="TestStrat")

    # Validate results
    assert not trades.empty, "Should generate trades"
    assert len(trades) >= 1, "Should have at least 1 closed trade"
    
    first_trade = trades.iloc[0]
    assert first_trade["PairName"] == "EUR/USD"
    assert first_trade["StrategyName"] == "TestStrat"
    assert first_trade["Direction"] == "LONG"
    
    # Entry price should be Close + Spread/2 * pip_size
    # At t=0 Close=1.1005, Spread=1.0, PipSize=0.0001 -> Entry = 1.1005 + 0.5 * 0.0001 = 1.10055
    assert first_trade["EntryPrice"] == pytest.approx(1.10055)
    
    # Exit price at t=2 (on SELL signal) Close=1.1015, Spread=1.0, PipSize=0.0001 -> Exit = 1.1015 - 0.5 * 0.0001 = 1.10145
    assert first_trade["ExitPrice"] == pytest.approx(1.10145)

    # PnL in pips: (1.10145 - 1.10055)/0.0001 = 9.0 pips.
    # But commission is paid ($7 per round turn).
    # EUR/USD pip value is 10.0 per standard lot.
    # PnL = 9.0 * 10.0 * 1.0 - 7.0 = $83.0.
    assert first_trade["PnL_Pips"] == pytest.approx(9.0)
    assert first_trade["PnL"] == pytest.approx(83.0)

def test_metrics_calculator():
    # 1. Test trade metrics
    trades_data = {
        "PnL": [100.0, -50.0, 200.0, -100.0, 150.0],
        "PnL_Pips": [10.0, -5.0, 20.0, -10.0, 15.0],
        "IsOpen": [False] * 5
    }
    df_trades = pd.DataFrame(trades_data)
    
    metrics = BacktestMetricsCalculator.calculate_trade_metrics(df_trades)
    assert metrics["total_trades"] == 5
    assert metrics["win_rate"] == 0.6
    assert metrics["total_pnl"] == 300.0
    assert metrics["expectancy"] == 60.0
    assert metrics["max_consec_losses"] == 1
    
    # Gross Profit = 100 + 200 + 150 = 450
    # Gross Loss = 50 + 100 = 150
    # Profit Factor = 450 / 150 = 3.0
    assert metrics["profit_factor"] == 3.0

    # 2. Test equity metrics
    equity_curve = [100000.0, 100100.0, 100050.0, 100250.0, 100150.0, 100300.0]
    eq_metrics = BacktestMetricsCalculator.calculate_equity_metrics(equity_curve, initial_capital=100000.0)
    
    assert eq_metrics["total_return"] == pytest.approx(0.003)
    assert eq_metrics["max_drawdown"] > 0.0
    
    # Peak at 100250, drop to 100150 -> drawdown = (100250 - 100150)/100250 = 100/100250 = 0.0009975
    assert eq_metrics["max_drawdown"] == pytest.approx(100.0 / 100250.0)
