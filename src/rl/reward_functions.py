import numpy as np

def calculate_pnl_reward(realized_pnl, unrealized_pnl, step_cost):
    """
    Standard reward: Net change in total equity (realized + unrealized PnL) minus transaction costs.
    """
    return realized_pnl + unrealized_pnl - step_cost

def calculate_sharpe_reward(returns, lookback=24):
    """
    Risk-adjusted reward: Sharpe-ratio-like reward based on mean of recent returns
    divided by their standard deviation.
    """
    if len(returns) < 2:
        return 0.0
    recent_rets = returns[-lookback:]
    mean_ret = np.mean(recent_rets)
    std_ret = np.std(recent_rets)
    if std_ret == 0:
        return 0.0
    # Annualized Sharpe ratio estimation for the reward
    return (mean_ret / std_ret) * np.sqrt(24 * 252)

def calculate_drawdown_penalized_reward(pnl, current_drawdown, penalty_factor=2.0):
    """
    Drawdown-penalized reward: penalizes the agent heavily if it goes into drawdowns,
    encouraging preservation of capital.
    """
    return pnl - (penalty_factor * current_drawdown)
