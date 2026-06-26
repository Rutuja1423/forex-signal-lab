import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.backtesting.backtester import ForexBacktester
from src.backtesting.metrics import BacktestMetricsCalculator
from src.signals.composite import CompositeSignalEngine

class ForexWalkForwardOptimizer:
    """
    Executes Walk-Forward Optimization for Composite Forex Signals.
    Splits data chronologically, optimizes indicator weights on in-sample folds,
    and returns out-of-sample trade logs and equity curves.
    """
    def __init__(self, initial_capital=100000.0, lot_size=100000):
        self.initial_capital = initial_capital
        self.lot_size = lot_size
        self.backtester = ForexBacktester(initial_capital=initial_capital, lot_size=lot_size)
        
        # Define candidate parameter sets (indicator weights)
        self.candidate_weights = [
            # Balanced (Baseline)
            {"MA": 0.25, "RSI": 0.20, "MACD": 0.20, "BB": 0.15, "Ichimoku": 0.20},
            # Trend-Following Dominant
            {"MA": 0.40, "RSI": 0.10, "MACD": 0.30, "BB": 0.10, "Ichimoku": 0.10},
            # Mean-Reversion Dominant
            {"MA": 0.10, "RSI": 0.40, "MACD": 0.10, "BB": 0.30, "Ichimoku": 0.10},
            # Momentum/Oscillator Dominant
            {"MA": 0.15, "RSI": 0.35, "MACD": 0.35, "BB": 0.05, "Ichimoku": 0.10},
            # Volatility Dominant
            {"MA": 0.10, "RSI": 0.15, "MACD": 0.15, "BB": 0.50, "Ichimoku": 0.10}
        ]

    def split_folds(self, df, train_months=6, test_months=2):
        """
        Generates datetime boundaries for walk-forward folds.
        """
        df = df.copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        min_date = df["DateTime"].min()
        max_date = df["DateTime"].max()
        
        folds = []
        current_start = min_date
        
        while True:
            # Calculate train end date
            train_end = current_start + pd.DateOffset(months=train_months)
            # Calculate test end date
            test_end = train_end + pd.DateOffset(months=test_months)
            
            if test_end > max_date:
                # Add one final fold if possible, or stop
                if train_end < max_date:
                    folds.append((current_start, train_end, train_end, max_date))
                break
                
            folds.append((current_start, train_end, train_end, test_end))
            # Roll forward by test window length (non-overlapping test periods)
            current_start = current_start + pd.DateOffset(months=test_months)
            
        return folds

    def run_optimization(self, df_prices, train_months=6, test_months=2, strategy_name="WalkForward_Composite"):
        """
        Executes the walk-forward optimization routine.
        """
        df_prices = df_prices.copy()
        df_prices["DateTime"] = pd.to_datetime(df_prices["DateTime"])
        
        folds = self.split_folds(df_prices, train_months, test_months)
        print(f"Generated {len(folds)} Walk-Forward folds.")
        
        oos_trades_all = []
        oos_equity_curves = []
        current_equity_start = self.initial_capital
        
        for idx, (train_start, train_end, test_start, test_end) in enumerate(folds):
            print(f"\n--- Fold {idx+1}/{len(folds)} ---")
            print(f"  In-Sample (Train): {train_start.strftime('%Y-%m-%d')} to {train_end.strftime('%Y-%m-%d')}")
            print(f"  Out-of-Sample (Test): {test_start.strftime('%Y-%m-%d')} to {test_end.strftime('%Y-%m-%d')}")
            
            # Slice datasets
            train_df = df_prices[(df_prices["DateTime"] >= train_start) & (df_prices["DateTime"] < train_end)]
            test_df = df_prices[(df_prices["DateTime"] >= test_start) & (df_prices["DateTime"] <= test_end)]
            
            if train_df.empty or test_df.empty:
                print("  Skipping fold due to empty slice.")
                continue
                
            # Optimize Weights on In-Sample
            best_weights = None
            best_sharpe = -np.inf
            best_params_idx = 0
            
            for w_idx, weights in enumerate(self.candidate_weights):
                # Generate signals
                engine = CompositeSignalEngine(weights=weights)
                
                # Apply signals to training set
                results = []
                for name, group in train_df.groupby("PairName"):
                    res = engine.generate_composite_signals(group)
                    results.append(res)
                train_signals = pd.concat(results, ignore_index=True)
                
                # Backtest on training set
                # Start each train fold with a standard $100k for fair comparison
                temp_backtester = ForexBacktester(initial_capital=100000.0, lot_size=self.lot_size)
                _, eq_curve = temp_backtester.run_backtest(train_df, train_signals, strategy_name=strategy_name)
                
                # Calculate Sharpe
                metrics = BacktestMetricsCalculator.calculate_equity_metrics(eq_curve["Equity"].values, initial_capital=100000.0)
                sharpe = metrics.get("sharpe_ratio", -10.0)
                
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_weights = weights
                    best_params_idx = w_idx
                    
            print(f"  Best Candidate Index: {best_params_idx} with In-Sample Sharpe: {best_sharpe:.2f}")
            print(f"  Optimal Weights: {best_weights}")
            
            # Run on Out-of-Sample with Optimal Weights
            engine_oos = CompositeSignalEngine(weights=best_weights)
            results_oos = []
            for name, group in test_df.groupby("PairName"):
                res = engine_oos.generate_composite_signals(group)
                results_oos.append(res)
            test_signals = pd.concat(results_oos, ignore_index=True)
            
            # Backtest out-of-sample
            # Carry over equity from previous fold
            fold_backtester = ForexBacktester(initial_capital=current_equity_start, lot_size=self.lot_size)
            fold_trades, fold_eq = fold_backtester.run_backtest(test_df, test_signals, strategy_name=strategy_name)
            
            # Record out-of-sample trades
            if not fold_trades.empty:
                # Offset trade IDs to prevent duplicate IDs
                start_id = len(oos_trades_all) + 1
                fold_trades["TradeID"] = range(start_id, start_id + len(fold_trades))
                oos_trades_all.append(fold_trades)
                
            oos_equity_curves.append(fold_eq)
            
            # Set next starting equity
            if not fold_eq.empty:
                current_equity_start = fold_eq["Equity"].iloc[-1]
                
        # Combine Out-of-Sample Results
        if oos_trades_all:
            final_trades_df = pd.concat(oos_trades_all, ignore_index=True)
        else:
            final_trades_df = pd.DataFrame()
            
        if oos_equity_curves:
            final_equity_df = pd.concat(oos_equity_curves, ignore_index=True)
            # Remove duplicate timestamps if test sets overlap at boundary
            final_equity_df = final_equity_df.drop_duplicates(subset=["DateTime"]).reset_index(drop=True)
        else:
            final_equity_df = pd.DataFrame()
            
        print("\nWalk-Forward Optimization Completed.")
        return final_trades_df, final_equity_df

if __name__ == "__main__":
    # Test script on actual processed data
    features_path = "data/processed/features_full_cleaned_data.csv"
    if os.path.exists(features_path):
        print("Loading price features data...")
        df = pd.read_csv(features_path)
        
        optimizer = ForexWalkForwardOptimizer()
        trades, equity = optimizer.run_optimization(df, train_months=6, test_months=3)
        
        print("\n=== Walk-Forward Out-of-Sample Performance Summary ===")
        print(f"Total Trades: {len(trades)}")
        if not trades.empty:
            print(f"Total Realized PnL: ${trades['PnL'].sum():,.2f}")
            wins = trades[trades["PnL"] > 0]
            print(f"Win Rate: {len(wins)/len(trades)*100:.2f}%")
        if not equity.empty:
            final_eq = equity["Equity"].iloc[-1]
            print(f"Starting Capital: $100,000.00")
            print(f"Ending Capital: ${final_eq:,.2f}")
            
            # Save results
            os.makedirs("visualizations", exist_ok=True)
            trades.to_csv("visualizations/walk_forward_trades.csv", index=False)
            equity.to_csv("visualizations/walk_forward_equity.csv", index=False)
            print("Saved walk-forward results to visualizations/")
