import os
import pandas as pd
import numpy as np

def create_star_schema(
    features_path="data/processed/features_full_cleaned_data.csv",
    tradelog_path="data/trade_log.csv",
    output_dir="powerbi/data_model"
):
    os.makedirs(output_dir, exist_ok=True)
    print("Generating Star Schema Dimension and Fact tables...")
    
    # ----------------------------------------------------
    # 1. DimCurrencyPair
    # ----------------------------------------------------
    dim_pairs = pd.DataFrame([
        {
            "PairID": 1,
            "PairName": "EUR/USD",
            "BaseCurrency": "EUR",
            "QuoteCurrency": "USD",
            "Region": "Europe/US",
            "PipSize": 0.0001
        },
        {
            "PairID": 2,
            "PairName": "USD/JPY",
            "BaseCurrency": "USD",
            "QuoteCurrency": "JPY",
            "Region": "Asia",
            "PipSize": 0.01
        },
        {
            "PairID": 3,
            "PairName": "GBP/USD",
            "BaseCurrency": "GBP",
            "QuoteCurrency": "USD",
            "Region": "Europe/US",
            "PipSize": 0.0001
        },
        {
            "PairID": 4,
            "PairName": "AUD/USD",
            "BaseCurrency": "AUD",
            "QuoteCurrency": "USD",
            "Region": "Pacific/US",
            "PipSize": 0.0001
        },
        {
            "PairID": 5,
            "PairName": "USD/INR",
            "BaseCurrency": "USD",
            "QuoteCurrency": "INR",
            "Region": "Asia",
            "PipSize": 0.01
        }
    ])
    dim_pairs.to_csv(os.path.join(output_dir, "dim_currency_pair.csv"), index=False)
    print("  Saved dim_currency_pair.csv")

    # ----------------------------------------------------
    # 2. DimStrategy
    # ----------------------------------------------------
    dim_strategies = pd.DataFrame([
        {
            "StrategyID": 1,
            "StrategyName": "MA_Cross",
            "Description": "Dual EMA 10/50 Crossover Signal",
            "Category": "Technical Analysis"
        },
        {
            "StrategyID": 2,
            "StrategyName": "RSI_Reversal",
            "Description": "RSI Overbought/Oversold Reversal Signal",
            "Category": "Technical Analysis"
        },
        {
            "StrategyID": 3,
            "StrategyName": "MACD_Trend",
            "Description": "MACD Signal Line Crossover",
            "Category": "Technical Analysis"
        },
        {
            "StrategyID": 4,
            "StrategyName": "ML_RF",
            "Description": "Random Forest Signal Classifier",
            "Category": "Machine Learning"
        },
        {
            "StrategyID": 5,
            "StrategyName": "ML_XGB",
            "Description": "XGBoost Signal Classifier",
            "Category": "Machine Learning"
        },
        {
            "StrategyID": 6,
            "StrategyName": "RL_PPO",
            "Description": "PPO Reinforcement Learning Agent",
            "Category": "Reinforcement Learning"
        },
        {
            "StrategyID": 7,
            "StrategyName": "Composite",
            "Description": "Weighted Multi-Indicator Signal",
            "Category": "Technical Analysis"
        }
    ])
    dim_strategies.to_csv(os.path.join(output_dir, "dim_strategy.csv"), index=False)
    print("  Saved dim_strategy.csv")

    # ----------------------------------------------------
    # Load Main Data for Date/Time Dimensions
    # ----------------------------------------------------
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Feature data not found at {features_path}. Run feature engineering first.")
    
    df = pd.read_csv(features_path)
    df["DateTime"] = pd.to_datetime(df["DateTime"]).dt.tz_localize(None)
    
    # ----------------------------------------------------
    # 3. DimDate
    # ----------------------------------------------------
    # Extract unique dates
    unique_dates = df["DateTime"].dt.normalize().dropna().tolist()
    # Add any dates from trade_log entry/exit as well to prevent gaps
    trade_df = pd.read_csv(tradelog_path)
    trade_entry_dates = pd.to_datetime(trade_df["EntryDateTime"]).dt.tz_localize(None).dt.normalize().dropna().tolist()
    trade_exit_dates = pd.to_datetime(trade_df["ExitDateTime"]).dt.tz_localize(None).dt.normalize().dropna().tolist()
    
    # Combine lists and drop duplicates
    combined_dates = list(set(unique_dates + trade_entry_dates + trade_exit_dates))
    all_dates = pd.Series(combined_dates).sort_values().reset_index(drop=True)
    
    dim_date = pd.DataFrame({
        "DateKey": all_dates.dt.strftime("%Y%m%d").astype(int),
        "Date": all_dates.dt.strftime("%Y-%m-%d"),
        "Year": all_dates.dt.year,
        "Quarter": all_dates.dt.quarter,
        "Month": all_dates.dt.month,
        "MonthName": all_dates.dt.strftime("%B"),
        "Day": all_dates.dt.day,
        "DayOfWeek": all_dates.dt.dayofweek + 1, # 1=Monday, 7=Sunday
        "DayName": all_dates.dt.strftime("%A"),
        "IsWeekend": all_dates.dt.dayofweek.isin([5, 6]).astype(int)
    })
    dim_date.to_csv(os.path.join(output_dir, "dim_date.csv"), index=False)
    print("  Saved dim_date.csv")

    # ----------------------------------------------------
    # 4. DimTime
    # ----------------------------------------------------
    # 24 Hours time dimension
    time_rows = []
    for hour in range(24):
        # Session labels
        if 13 <= hour < 16:
            session = "London-NY Overlap"
            multiplier = 0.8
            liq_score = 1.5
        elif 7 <= hour < 16:
            session = "London"
            multiplier = 1.0
            liq_score = 1.2
        elif 16 <= hour < 21:
            session = "NY"
            multiplier = 1.0
            liq_score = 1.1
        elif 0 <= hour < 9:
            session = "Tokyo"
            multiplier = 1.3
            liq_score = 0.7
        elif hour >= 22 or hour < 7:
            session = "Sydney"
            multiplier = 1.5
            liq_score = 0.4
        else:
            session = "Quiet"
            multiplier = 1.2
            liq_score = 0.5
            
        time_rows.append({
            "TimeKey": f"{hour:02d}0000",
            "Hour": hour,
            "Session": session,
            "SessionRiskMultiplier": multiplier,
            "LiquidityScore": liq_score
        })
    dim_time = pd.DataFrame(time_rows)
    dim_time.to_csv(os.path.join(output_dir, "dim_time.csv"), index=False)
    print("  Saved dim_time.csv")

    # ----------------------------------------------------
    # 5. FactMarketData
    # ----------------------------------------------------
    df["DateKey"] = df["DateTime"].dt.strftime("%Y%m%d").astype(int)
    df["TimeKey"] = df["DateTime"].dt.strftime("%H0000")
    df["DateTimeKey"] = df["DateTime"].dt.strftime("%Y%m%d%H").astype(int)
    
    # Selection of core indicators to keep fact table size reasonable
    market_cols = [
        "DateTimeKey", "DateKey", "TimeKey", "PairID",
        "Open", "High", "Low", "Close", "Volume", "Spread",
        "Return_1H", "Vol_20H", "RSI_14", "MACD", "MACD_Hist",
        "BB_PctB", "BB_Bandwidth", "ATR_14", "Regime"
    ]
    fact_market = df[market_cols].copy()
    fact_market.to_csv(os.path.join(output_dir, "fact_market_data.csv"), index=False)
    print("  Saved fact_market_data.csv")

    # ----------------------------------------------------
    # 6. FactTrades (from provided trade_log.csv)
    # ----------------------------------------------------
    pair_map = dict(zip(dim_pairs["PairName"], dim_pairs["PairID"]))
    strategy_map = dict(zip(dim_strategies["StrategyName"], dim_strategies["StrategyID"]))
    
    trade_df["PairID"] = trade_df["PairName"].map(pair_map)
    trade_df["StrategyID"] = trade_df["StrategyName"].map(strategy_map)
    
    # Standardize Entry/Exit DateTime keys
    entry_dt = pd.to_datetime(trade_df["EntryDateTime"])
    trade_df["EntryDateKey"] = entry_dt.dt.strftime("%Y%m%d").astype(int)
    trade_df["EntryTimeKey"] = entry_dt.dt.strftime("%H0000")
    
    exit_dt = pd.to_datetime(trade_df["ExitDateTime"])
    trade_df["ExitDateKey"] = exit_dt.dt.strftime("%Y%m%d").fillna(0).astype(int)
    trade_df["ExitTimeKey"] = exit_dt.dt.strftime("%H0000").fillna("000000")
    
    # Commission is $7.0 standard round-turn in raw file. Let's ensure it's filled
    trade_df["Commission"] = trade_df["Commission"].fillna(7.0).astype(float)
    trade_df["IsOpen"] = trade_df["IsOpen"].astype(bool)
    
    trade_cols = [
        "TradeID", "PairID", "StrategyID", "SignalType", "Direction",
        "EntryPrice", "ExitPrice", "EntryDateKey", "EntryTimeKey",
        "ExitDateKey", "ExitTimeKey", "PositionSize", "PnL", "PnL_Pips",
        "HoldingDays", "Commission", "IsOpen"
    ]
    fact_trades = trade_df[trade_cols].copy()
    fact_trades.to_csv(os.path.join(output_dir, "fact_trades.csv"), index=False)
    print("  Saved fact_trades.csv")

    # ----------------------------------------------------
    # 7. FactSignals (placeholder for signals generated in backtest)
    # ----------------------------------------------------
    # We create a simple seed of historical signals based on trade_log entries
    signals = []
    sig_id = 1
    for idx, row in trade_df.iterrows():
        signals.append({
            "SignalID": sig_id,
            "DateTimeKey": int(pd.to_datetime(row["EntryDateTime"]).strftime("%Y%m%d%H")),
            "PairID": row["PairID"],
            "StrategyID": row["StrategyID"],
            "SignalType": row["SignalType"],
            "Confidence": round(np.random.uniform(0.6, 0.95), 2)
        })
        sig_id += 1
        
    fact_signals = pd.DataFrame(signals)
    fact_signals.to_csv(os.path.join(output_dir, "fact_signals.csv"), index=False)
    print("  Saved fact_signals.csv")
    print("Star Schema design exported successfully!")

if __name__ == "__main__":
    create_star_schema()
