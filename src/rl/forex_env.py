import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np
from src.rl.reward_functions import calculate_pnl_reward, calculate_sharpe_reward, calculate_drawdown_penalized_reward

class ForexTradingEnv(gym.Env):
    """
    Custom Gymnasium Environment for Forex trading.
    Allows training RL agents on single or multiple currency pairs.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, df, reward_type="pnl", lot_size=100000, start_capital=100000.0):
        super(ForexTradingEnv, self).__init__()
        
        self.df = df.sort_values("DateTime").reset_index(drop=True)
        self.reward_type = reward_type
        self.lot_size = lot_size
        self.start_capital = start_capital
        
        # Features used for training
        self.feature_cols = [
            "Close", "Volume", "RSI_14", "MACD", "MACD_Hist", 
            "BB_PctB", "SMA_10", "SMA_50", "ATR_14"
        ]
        
        # Action space: 0=HOLD/do nothing, 1=BUY/LONG, 2=SELL/SHORT
        self.action_space = spaces.Discrete(3)
        
        # Observation space: feature columns + position state + unrealized PnL + holding days
        # Position state: 0=FLAT, 1=LONG, -1=SHORT
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.feature_cols) + 3,),
            dtype=np.float32
        )
        
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initial state variables
        self.current_step = 0
        self.capital = self.start_capital
        self.position = 0 # 0=FLAT, 1=LONG, -1=SHORT
        self.entry_price = 0.0
        self.holding_days = 0.0
        self.unrealized_pnl = 0.0
        self.realized_pnl = 0.0
        
        self.equity_history = [self.start_capital]
        self.returns_history = []
        self.max_equity = self.start_capital
        self.drawdown = 0.0
        
        # Reset observation
        obs = self._get_observation()
        info = {}
        
        return obs, info

    def _get_observation(self):
        # Current candle features
        row = self.df.iloc[self.current_step]
        features = row[self.feature_cols].values.astype(np.float32)
        
        # Combine with state features
        state = np.array([self.position, self.unrealized_pnl, self.holding_days], dtype=np.float32)
        return np.concatenate([features, state])

    def _get_pip_metrics(self):
        row = self.df.iloc[self.current_step]
        pair_name = row["PairName"]
        
        # Pip Size and Value per standard lot (100k)
        if "JPY" in pair_name or "INR" in pair_name:
            pip_size = 0.01
            pip_value = 100.0 # USD pip value per lot based on trade_log.csv
        else:
            pip_size = 0.0001
            pip_value = 10.0 # USD pip value per lot
            
        return pip_size, pip_value, pair_name

    def step(self, action):
        row = self.df.iloc[self.current_step]
        close = row["Close"]
        spread = row["Spread"]
        
        pip_size, pip_value, pair_name = self._get_pip_metrics()
        commission = 7.0 # commission per round-turn standard lot
        
        realized_pnl_step = 0.0
        cost_step = 0.0
        
        # Apply actions
        # Action mappings: 0=HOLD, 1=BUY/LONG, 2=SELL/SHORT
        if action == 1: # LONG
            if self.position == 0: # Open Long
                self.position = 1
                # Spread is paid as half-spread execution slippage on entry
                self.entry_price = close + (spread / 2.0) * pip_size
                cost_step += commission / 2.0
                self.holding_days = 0.0
            elif self.position == -1: # Close Short and Open Long
                # Close short
                pips = (self.entry_price - close) / pip_size - (spread / 2.0)
                realized_pnl_step += pips * pip_value - commission / 2.0
                cost_step += commission / 2.0
                
                # Open long
                self.position = 1
                self.entry_price = close + (spread / 2.0) * pip_size
                cost_step += commission / 2.0
                self.holding_days = 0.0
                
        elif action == 2: # SHORT
            if self.position == 0: # Open Short
                self.position = -1
                self.entry_price = close - (spread / 2.0) * pip_size
                cost_step += commission / 2.0
                self.holding_days = 0.0
            elif self.position == 1: # Close Long and Open Short
                # Close long
                pips = (close - self.entry_price) / pip_size - (spread / 2.0)
                realized_pnl_step += pips * pip_value - commission / 2.0
                cost_step += commission / 2.0
                
                # Open short
                self.position = -1
                self.entry_price = close - (spread / 2.0) * pip_size
                cost_step += commission / 2.0
                self.holding_days = 0.0
                
        # If action is 0 (HOLD), maintain current position
        
        # Advance candle step
        self.current_step += 1
        
        # Check termination
        done = self.current_step >= len(self.df) - 1
        
        # Update holding days and unrealized PnL based on new close price
        if self.position != 0:
            self.holding_days += 1.0 / 24.0 # hourly step is 1/24 of a day
            new_close = self.df.iloc[self.current_step]["Close"]
            
            # Unrealized PnL (including half spread cost to exit)
            exit_spread = self.df.iloc[self.current_step]["Spread"]
            if self.position == 1: # LONG
                pips = (new_close - self.entry_price) / pip_size - (exit_spread / 2.0)
            else: # SHORT
                pips = (self.entry_price - new_close) / pip_size - (exit_spread / 2.0)
                
            self.unrealized_pnl = pips * pip_value - commission / 2.0
        else:
            self.unrealized_pnl = 0.0
            
        # Update realized P&L and capital
        self.realized_pnl += realized_pnl_step
        self.capital += realized_pnl_step - cost_step
        
        # Total equity
        current_equity = self.capital + self.unrealized_pnl
        self.equity_history.append(current_equity)
        
        # Calculate returns
        step_return = (current_equity - self.equity_history[-2]) / self.equity_history[-2]
        self.returns_history.append(step_return)
        
        # Drawdown tracker
        if current_equity > self.max_equity:
            self.max_equity = current_equity
        self.drawdown = (self.max_equity - current_equity) / self.max_equity
        
        # Calculate Reward
        reward = 0.0
        if self.reward_type == "pnl":
            reward = calculate_pnl_reward(realized_pnl_step, self.unrealized_pnl, cost_step)
        elif self.reward_type == "sharpe":
            reward = calculate_sharpe_reward(self.returns_history)
        elif self.reward_type == "drawdown":
            reward = calculate_drawdown_penalized_reward(
                realized_pnl_step + self.unrealized_pnl - cost_step,
                self.drawdown
            )
            
        # Get next observation
        obs = self._get_observation()
        
        # Info dictionary for debugging
        info = {
            "equity": current_equity,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "position": self.position,
            "drawdown": self.drawdown,
            "pair_name": pair_name
        }
        
        # Truncated is false for standard gym env without time limit wrappers
        truncated = False
        
        return obs, reward, done, truncated, info

    def render(self):
        pass
