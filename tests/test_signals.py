import pytest
import pandas as pd
import numpy as np
from src.signals.moving_average import MovingAverageSignalGenerator
from src.signals.rsi import RSISignalGenerator
from src.signals.macd import MACDSignalGenerator
from src.signals.bollinger import BollingerBandSignalGenerator
from src.signals.ichimoku import IchimokuSignalGenerator
from src.signals.composite import CompositeSignalEngine

@pytest.fixture
def mock_df():
    """Generates a mock dataframe containing columns needed for signal generation."""
    np.random.seed(42)
    n = 100
    times = pd.date_range("2026-01-01", periods=n, freq="H")
    
    # Generate prices mimicking indicators
    close = 1.1000 + np.cumsum(np.random.normal(0, 0.002, n))
    sma_10 = pd.Series(close).rolling(10).mean().fillna(1.1000).values
    sma_50 = pd.Series(close).rolling(50).mean().fillna(1.1000).values
    
    rsi = 50 + np.random.normal(0, 10, n)
    rsi = np.clip(rsi, 0, 100)
    
    macd = np.random.normal(0, 0.0005, n)
    macd_signal = np.random.normal(0, 0.0004, n)
    macd_hist = macd - macd_signal
    
    bb_pctb = 0.5 + np.random.normal(0, 0.2, n)
    bb_pctb = np.clip(bb_pctb, -0.2, 1.2)
    
    # Ichimoku
    tenkan = close * 1.001
    kijun = close * 0.999
    senkou_a = close * 1.002
    senkou_b = close * 0.998
    
    df = pd.DataFrame({
        "DateTime": times,
        "PairName": ["EUR/USD"] * n,
        "Close": close,
        "SMA_10": sma_10,
        "SMA_50": sma_50,
        "RSI_14": rsi,
        "MACD": macd,
        "MACD_Signal": macd_signal,
        "MACD_Hist": macd_hist,
        "BB_PctB": bb_pctb,
        "Ichimoku_Tenkan": tenkan,
        "Ichimoku_Kijun": kijun,
        "Ichimoku_Senkou_A": senkou_a,
        "Ichimoku_Senkou_B": senkou_b
    })
    return df

def test_moving_average_generator(mock_df):
    gen = MovingAverageSignalGenerator()
    signals = gen.generate_signals(mock_df)
    assert len(signals) == len(mock_df)
    assert set(signals.unique()).issubset({-1, 0, 1})

def test_rsi_generator(mock_df):
    gen = RSISignalGenerator()
    signals = gen.generate_signals(mock_df)
    assert len(signals) == len(mock_df)
    assert set(signals.unique()).issubset({-1, 0, 1})

def test_macd_generator(mock_df):
    gen = MACDSignalGenerator()
    signals = gen.generate_signals(mock_df)
    assert len(signals) == len(mock_df)
    assert set(signals.unique()).issubset({-1, 0, 1})

def test_bollinger_generator(mock_df):
    gen = BollingerBandSignalGenerator()
    signals = gen.generate_signals(mock_df)
    assert len(signals) == len(mock_df)
    assert set(signals.unique()).issubset({-1, 0, 1})

def test_ichimoku_generator(mock_df):
    gen = IchimokuSignalGenerator()
    signals = gen.generate_signals(mock_df)
    assert len(signals) == len(mock_df)
    assert set(signals.unique()).issubset({-1, 0, 1})

def test_composite_signal_engine(mock_df):
    engine = CompositeSignalEngine()
    res = engine.generate_composite_signals(mock_df)
    assert len(res) == len(mock_df)
    assert "Composite_Score" in res.columns
    assert "SignalType" in res.columns
    assert set(res["SignalType"].unique()).issubset({"STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"})
