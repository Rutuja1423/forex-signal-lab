import numpy as np
import pandas as pd

class BacktestMetricsCalculator:
    """
    Computes professional backtesting metrics from trade logs and equity curves.
    """
    @staticmethod
    def calculate_trade_metrics(trades_df):
        """
        Calculates trade-level statistics from a trade log DataFrame.
        Expected columns: 'PnL', 'PnL_Pips', 'Direction' (BUY/SELL), 'PairName', 'StrategyName'
        """
        metrics = {}
        if trades_df.empty:
            return {
                "total_trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "win_loss_ratio": 0.0,
                "total_pnl": 0.0, "expectancy": 0.0, "max_consec_losses": 0
            }
        
        closed_trades = trades_df[trades_df["IsOpen"] == False] if "IsOpen" in trades_df.columns else trades_df
        
        pnl = closed_trades["PnL"].values
        n_trades = len(pnl)
        
        metrics["total_trades"] = n_trades
        metrics["total_pnl"] = float(np.sum(pnl))
        
        if n_trades == 0:
            metrics["win_rate"] = 0.0
            metrics["profit_factor"] = 0.0
            metrics["avg_win"] = 0.0
            metrics["avg_loss"] = 0.0
            metrics["win_loss_ratio"] = 0.0
            metrics["expectancy"] = 0.0
            metrics["max_consec_losses"] = 0
            return metrics
            
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        
        n_wins = len(wins)
        n_losses = len(losses)
        
        win_rate = n_wins / n_trades
        metrics["win_rate"] = float(win_rate)
        
        gross_profit = float(np.sum(wins)) if n_wins > 0 else 0.0
        gross_loss = float(np.abs(np.sum(losses))) if n_losses > 0 else 0.0
        
        metrics["profit_factor"] = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
        
        avg_win = float(np.mean(wins)) if n_wins > 0 else 0.0
        avg_loss = float(np.mean(losses)) if n_losses > 0 else 0.0
        
        metrics["avg_win"] = avg_win
        metrics["avg_loss"] = avg_loss
        metrics["win_loss_ratio"] = abs(avg_win / avg_loss) if avg_loss != 0 else avg_win
        
        # Expectancy = (Win Rate * Avg Win) + (Loss Rate * Avg Loss)
        metrics["expectancy"] = (win_rate * avg_win) + ((1.0 - win_rate) * avg_loss)
        
        # Max consecutive losses
        consec = 0
        max_consec = 0
        for val in pnl:
            if val <= 0:
                consec += 1
                max_consec = max(max_consec, consec)
            else:
                consec = 0
        metrics["max_consec_losses"] = max_consec
        
        return metrics

    @staticmethod
    def calculate_equity_metrics(equity_curve, initial_capital=100000.0, risk_free_rate=0.0):
        """
        Calculates performance and risk ratios from an equity curve series.
        Args:
            equity_curve (pd.Series or np.ndarray): Daily or step-by-step equity values.
        """
        metrics = {}
        equity = np.array(equity_curve)
        if len(equity) < 2:
            return {
                "sharpe_ratio": 0.0, "sortino_ratio": 0.0, "max_drawdown": 0.0,
                "calmar_ratio": 0.0, "recovery_factor": 0.0, "total_return": 0.0,
                "annualized_return": 0.0, "annualized_vol": 0.0
            }
            
        total_return = (equity[-1] - initial_capital) / initial_capital
        metrics["total_return"] = float(total_return)
        
        # Daily returns (assuming step-by-step is hourly/daily)
        returns = np.diff(equity) / equity[:-1]
        
        # Standardize to annualized (assuming hourly or daily. Let's assume daily/session steps of 252 periods/year)
        # In FX hourly, 24 * 252 = 6048 hours per year.
        # Let's detect step size based on length or default to 252 (daily)
        ann_factor = 252
        
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        
        ann_return = mean_ret * ann_factor
        ann_vol = std_ret * np.sqrt(ann_factor)
        
        metrics["annualized_return"] = float(ann_return)
        metrics["annualized_vol"] = float(ann_vol)
        
        # Sharpe Ratio
        rf_daily = risk_free_rate / ann_factor
        excess_returns = returns - rf_daily
        mean_excess = np.mean(excess_returns)
        metrics["sharpe_ratio"] = float((mean_excess / std_ret) * np.sqrt(ann_factor)) if std_ret > 0 else 0.0
        
        # Sortino Ratio
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.std(downside_returns)
        metrics["sortino_ratio"] = float((mean_excess / downside_std) * np.sqrt(ann_factor)) if downside_std > 0 else 0.0
        
        # Drawdown calculation
        peaks = np.maximum.accumulate(equity)
        drawdowns = (peaks - equity) / peaks
        max_dd = np.max(drawdowns)
        metrics["max_drawdown"] = float(max_dd)
        
        # Calmar Ratio = Annualized Return / Max Drawdown
        metrics["calmar_ratio"] = float(ann_return / max_dd) if max_dd > 0 else 0.0
        
        # Recovery Factor = Total Profit / Max Drawdown in currency
        pnl_dollars = equity[-1] - initial_capital
        peak_dollars = np.maximum.accumulate(equity)
        dd_dollars = peak_dollars - equity
        max_dd_dollars = np.max(dd_dollars)
        metrics["recovery_factor"] = float(pnl_dollars / max_dd_dollars) if max_dd_dollars > 0 else 0.0
        
        # Signal Quality Score: custom composite metric (0 to 100)
        # Win Rate * (1 - MaxDD) * log(Total Trades) style, or simpler:
        # We define a Signal Quality Score = Sharpe * (1 - MaxDD) * (Win Rate) scaled.
        return metrics

    @staticmethod
    def calculate_signal_quality_score(win_rate, profit_factor, max_dd, sharpe):
        """
        Combines multiple performance aspects into a normalized Signal Quality Score (0 to 100).
        """
        # Score normalized components
        wr_score = win_rate * 100.0
        pf_score = min(profit_factor / 3.0, 1.0) * 100.0 # Cap PF at 3.0
        dd_score = max(0.0, 1.0 - max_dd) * 100.0
        sh_score = min(max(sharpe, 0.0) / 3.0, 1.0) * 100.0 # Cap Sharpe at 3.0
        
        # Weighted average
        sqs = 0.25 * wr_score + 0.25 * pf_score + 0.25 * dd_score + 0.25 * sh_score
        return float(round(sqs, 2))
