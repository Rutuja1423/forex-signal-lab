import os
import pandas as pd
import numpy as np

class ForexBacktester:
    """
    Backtesting engine for multi-pair Forex strategies.
    Simulates executions, applies commissions and spreads, handles SL/TP,
    and constructs the portfolio equity curve.
    """
    def __init__(self, initial_capital=100000.0, lot_size=100000, commission_per_lot=7.0):
        self.initial_capital = initial_capital
        self.lot_size = lot_size
        self.commission_per_lot = commission_per_lot

    def get_pip_params(self, pair_name):
        """
        Returns pip size and pip value per standard lot (100k) for a given pair.
        """
        if "JPY" in pair_name or "INR" in pair_name:
            return 0.01, 100.0
        else:
            return 0.0001, 10.0

    def run_backtest(self, df_prices, df_signals, strategy_name="Composite", sl_pips=None, tp_pips=None):
        """
        Runs backtest on a dataset for a given strategy's signals.
        Args:
            df_prices (pd.DataFrame): Dataframe containing market candles (DateTime, PairName, Open, High, Low, Close, Spread, ATR_14)
            df_signals (pd.DataFrame): Dataframe containing signals (DateTime, PairName, SignalType)
                                       SignalType should be 'STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL'
            strategy_name (str): Name of the strategy for trade log attribution
        """
        # Ensure DateTime is index or sorted
        df_prices = df_prices.copy()
        df_prices["DateTime"] = pd.to_datetime(df_prices["DateTime"])
        df_signals = df_signals.copy()
        df_signals["DateTime"] = pd.to_datetime(df_signals["DateTime"])
        
        # Merge signals with prices
        df_merged = pd.merge(
            df_prices,
            df_signals[["DateTime", "PairName", "SignalType"]],
            on=["DateTime", "PairName"],
            how="left"
        )
        df_merged["SignalType"] = df_merged["SignalType"].fillna("HOLD")
        
        trades = []
        trade_id_counter = 1
        
        # Track open position per pair: None or dict
        open_positions = {}
        
        # Unique pairs
        pairs = df_merged["PairName"].unique()
        for p in pairs:
            open_positions[p] = None

        # Sort merged df by DateTime
        df_merged = df_merged.sort_values("DateTime").reset_index(drop=True)
        
        # Track portfolio equity over time
        portfolio_equity = []
        
        current_cash = self.initial_capital
        
        # Group by DateTime for step-by-step simulation
        grouped = df_merged.groupby("DateTime")
        
        for dt, group in grouped:
            dt_pd = pd.to_datetime(dt)
            unrealized_pnl = 0.0
            
            for idx, row in group.iterrows():
                pair = row["PairName"]
                close = row["Close"]
                high = row["High"]
                low = row["Low"]
                spread = row["Spread"]
                signal = row["SignalType"]
                atr = row.get("ATR_14", 0.01)
                
                pip_size, pip_value = self.get_pip_params(pair)
                pos = open_positions[pair]
                
                # 1. Check existing position for SL/TP hits first
                if pos is not None:
                    # Check if SL or TP was hit in this candle
                    sl_hit = False
                    tp_hit = False
                    exit_price = None
                    exit_reason = "Signal"
                    
                    if pos["Direction"] == "LONG":
                        # Check SL
                        if pos["SL"] is not None and low <= pos["SL"]:
                            sl_hit = True
                            exit_price = pos["SL"]
                            exit_reason = "SL"
                        # Check TP
                        elif pos["TP"] is not None and high >= pos["TP"]:
                            tp_hit = True
                            exit_price = pos["TP"]
                            exit_reason = "TP"
                    elif pos["Direction"] == "SHORT":
                        # Check SL
                        if pos["SL"] is not None and high >= pos["SL"]:
                            sl_hit = True
                            exit_price = pos["SL"]
                            exit_reason = "SL"
                        # Check TP
                        elif pos["TP"] is not None and low <= pos["TP"]:
                            tp_hit = True
                            exit_price = pos["TP"]
                            exit_reason = "TP"
                            
                    if sl_hit or tp_hit:
                        # Close position at SL/TP price
                        # Adjust for spread if exiting at SL/TP
                        pips = (exit_price - pos["EntryPrice"]) / pip_size if pos["Direction"] == "LONG" else (pos["EntryPrice"] - exit_price) / pip_size
                        # Subtract exit spread cost
                        pips -= spread / 2.0
                        
                        pnl = pips * pip_value * (pos["PositionSize"] / self.lot_size) - self.commission_per_lot
                        
                        holding_days = (dt_pd - pos["EntryDateTime"]).total_seconds() / (24.0 * 3600.0)
                        
                        # Save trade
                        trades.append({
                            "TradeID": trade_id_counter,
                            "PairName": pair,
                            "StrategyName": strategy_name,
                            "SignalType": exit_reason,
                            "Direction": pos["Direction"],
                            "EntryPrice": pos["EntryPrice"],
                            "ExitPrice": exit_price,
                            "EntryDateTime": pos["EntryDateTime"].strftime("%Y-%m-%d %H:%M:%S"),
                            "ExitDateTime": dt_pd.strftime("%Y-%m-%d %H:%M:%S"),
                            "PositionSize": pos["PositionSize"],
                            "PnL": round(pnl, 2),
                            "PnL_Pips": round(pips, 2),
                            "HoldingDays": round(holding_days, 3),
                            "Commission": self.commission_per_lot,
                            "IsOpen": False
                        })
                        trade_id_counter += 1
                        current_cash += pnl + self.commission_per_lot / 2.0
                        open_positions[pair] = None
                        pos = None
                
                # 2. Check Signals for reversals or new positions
                pos = open_positions[pair] # refresh pos state
                
                if pos is None:
                    # Flat -> check for entry
                    if signal in ["STRONG_BUY", "BUY"]:
                        # Enter Long
                        entry_price = close + (spread / 2.0) * pip_size
                        # SL/TP calculation
                        sl_price = entry_price - sl_pips * pip_size if sl_pips else (entry_price - 2.0 * atr if atr else None)
                        tp_price = entry_price + tp_pips * pip_size if tp_pips else (entry_price + 4.0 * atr if atr else None)
                        
                        open_positions[pair] = {
                            "Direction": "LONG",
                            "EntryPrice": entry_price,
                            "EntryDateTime": dt_pd,
                            "PositionSize": self.lot_size,
                            "SL": sl_price,
                            "TP": tp_price,
                            "Comm_Paid": self.commission_per_lot / 2.0
                        }
                        # Subtract entry commission
                        current_cash -= self.commission_per_lot / 2.0
                        
                    elif signal in ["STRONG_SELL", "SELL"]:
                        # Enter Short
                        entry_price = close - (spread / 2.0) * pip_size
                        sl_price = entry_price + sl_pips * pip_size if sl_pips else (entry_price + 2.0 * atr if atr else None)
                        tp_price = entry_price - tp_pips * pip_size if tp_pips else (entry_price - 4.0 * atr if atr else None)
                        
                        open_positions[pair] = {
                            "Direction": "SHORT",
                            "EntryPrice": entry_price,
                            "EntryDateTime": dt_pd,
                            "PositionSize": self.lot_size,
                            "SL": sl_price,
                            "TP": tp_price,
                            "Comm_Paid": self.commission_per_lot / 2.0
                        }
                        current_cash -= self.commission_per_lot / 2.0
                
                else:
                    # Open position -> check for signal-based exit or reversal
                    if pos["Direction"] == "LONG" and signal in ["STRONG_SELL", "SELL"]:
                        # Close Long and Open Short
                        exit_price = close - (spread / 2.0) * pip_size
                        pips = (exit_price - pos["EntryPrice"]) / pip_size
                        pnl = pips * pip_value * (pos["PositionSize"] / self.lot_size) - self.commission_per_lot
                        
                        holding_days = (dt_pd - pos["EntryDateTime"]).total_seconds() / (24.0 * 3600.0)
                        
                        trades.append({
                            "TradeID": trade_id_counter,
                            "PairName": pair,
                            "StrategyName": strategy_name,
                            "SignalType": "Reversal",
                            "Direction": "LONG",
                            "EntryPrice": pos["EntryPrice"],
                            "ExitPrice": exit_price,
                            "EntryDateTime": pos["EntryDateTime"].strftime("%Y-%m-%d %H:%M:%S"),
                            "ExitDateTime": dt_pd.strftime("%Y-%m-%d %H:%M:%S"),
                            "PositionSize": pos["PositionSize"],
                            "PnL": round(pnl, 2),
                            "PnL_Pips": round(pips, 2),
                            "HoldingDays": round(holding_days, 3),
                            "Commission": self.commission_per_lot,
                            "IsOpen": False
                        })
                        trade_id_counter += 1
                        current_cash += pnl + self.commission_per_lot / 2.0
                        
                        # Open Short
                        entry_price = close - (spread / 2.0) * pip_size
                        sl_price = entry_price + sl_pips * pip_size if sl_pips else (entry_price + 2.0 * atr if atr else None)
                        tp_price = entry_price - tp_pips * pip_size if tp_pips else (entry_price - 4.0 * atr if atr else None)
                        
                        open_positions[pair] = {
                            "Direction": "SHORT",
                            "EntryPrice": entry_price,
                            "EntryDateTime": dt_pd,
                            "PositionSize": self.lot_size,
                            "SL": sl_price,
                            "TP": tp_price,
                            "Comm_Paid": self.commission_per_lot / 2.0
                        }
                        current_cash -= self.commission_per_lot / 2.0
                        
                    elif pos["Direction"] == "SHORT" and signal in ["STRONG_BUY", "BUY"]:
                        # Close Short and Open Long
                        exit_price = close + (spread / 2.0) * pip_size
                        pips = (pos["EntryPrice"] - exit_price) / pip_size
                        pnl = pips * pip_value * (pos["PositionSize"] / self.lot_size) - self.commission_per_lot
                        
                        holding_days = (dt_pd - pos["EntryDateTime"]).total_seconds() / (24.0 * 3600.0)
                        
                        trades.append({
                            "TradeID": trade_id_counter,
                            "PairName": pair,
                            "StrategyName": strategy_name,
                            "SignalType": "Reversal",
                            "Direction": "SHORT",
                            "EntryPrice": pos["EntryPrice"],
                            "ExitPrice": exit_price,
                            "EntryDateTime": pos["EntryDateTime"].strftime("%Y-%m-%d %H:%M:%S"),
                            "ExitDateTime": dt_pd.strftime("%Y-%m-%d %H:%M:%S"),
                            "PositionSize": pos["PositionSize"],
                            "PnL": round(pnl, 2),
                            "PnL_Pips": round(pips, 2),
                            "HoldingDays": round(holding_days, 3),
                            "Commission": self.commission_per_lot,
                            "IsOpen": False
                        })
                        trade_id_counter += 1
                        current_cash += pnl + self.commission_per_lot / 2.0
                        
                        # Open Long
                        entry_price = close + (spread / 2.0) * pip_size
                        sl_price = entry_price - sl_pips * pip_size if sl_pips else (entry_price - 2.0 * atr if atr else None)
                        tp_price = entry_price + tp_pips * pip_size if tp_pips else (entry_price + 4.0 * atr if atr else None)
                        
                        open_positions[pair] = {
                            "Direction": "LONG",
                            "EntryPrice": entry_price,
                            "EntryDateTime": dt_pd,
                            "PositionSize": self.lot_size,
                            "SL": sl_price,
                            "TP": tp_price,
                            "Comm_Paid": self.commission_per_lot / 2.0
                        }
                        current_cash -= self.commission_per_lot / 2.0
            
            # 3. Calculate Unrealized PnL of all open positions for equity curve
            for pair, pos in open_positions.items():
                if pos is not None:
                    # Find the current close price for this pair at this timestamp
                    p_row = group[group["PairName"] == pair]
                    if not p_row.empty:
                        c_close = p_row.iloc[0]["Close"]
                        c_spread = p_row.iloc[0]["Spread"]
                        pip_size, pip_value = self.get_pip_params(pair)
                        
                        # Calculate unrealized pips adjusting for exit spread slippage
                        if pos["Direction"] == "LONG":
                            u_pips = (c_close - pos["EntryPrice"]) / pip_size - (c_spread / 2.0)
                        else:
                            u_pips = (pos["EntryPrice"] - c_close) / pip_size - (c_spread / 2.0)
                        
                        # Note: for unrealized PnL, we also subtract the exit half commission
                        u_pnl = u_pips * pip_value * (pos["PositionSize"] / self.lot_size) - self.commission_per_lot / 2.0
                        unrealized_pnl += u_pnl
                        
            # Record portfolio equity
            portfolio_equity.append({
                "DateTime": dt_pd,
                "Equity": current_cash + unrealized_pnl,
                "Cash": current_cash,
                "UnrealizedPnL": unrealized_pnl
            })
            
        # 4. Handle open positions at the end of backtest (close them out)
        final_dt = df_merged["DateTime"].max()
        for pair, pos in open_positions.items():
            if pos is not None:
                p_row = df_merged[(df_merged["DateTime"] == final_dt) & (df_merged["PairName"] == pair)]
                if not p_row.empty:
                    c_close = p_row.iloc[0]["Close"]
                    c_spread = p_row.iloc[0]["Spread"]
                    pip_size, pip_value = self.get_pip_params(pair)
                    
                    if pos["Direction"] == "LONG":
                        pips = (c_close - pos["EntryPrice"]) / pip_size - (c_spread / 2.0)
                    else:
                        pips = (pos["EntryPrice"] - c_close) / pip_size - (c_spread / 2.0)
                        
                    pnl = pips * pip_value * (pos["PositionSize"] / self.lot_size) - self.commission_per_lot
                    holding_days = (final_dt - pos["EntryDateTime"]).total_seconds() / (24.0 * 3600.0)
                    
                    trades.append({
                        "TradeID": trade_id_counter,
                        "PairName": pair,
                        "StrategyName": strategy_name,
                        "SignalType": "CloseEnd",
                        "Direction": pos["Direction"],
                        "EntryPrice": pos["EntryPrice"],
                        "ExitPrice": c_close,
                        "EntryDateTime": pos["EntryDateTime"].strftime("%Y-%m-%d %H:%M:%S"),
                        "ExitDateTime": final_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "PositionSize": pos["PositionSize"],
                        "PnL": round(pnl, 2),
                        "PnL_Pips": round(pips, 2),
                        "HoldingDays": round(holding_days, 3),
                        "Commission": self.commission_per_lot,
                        "IsOpen": False
                    })
                    trade_id_counter += 1
                    current_cash += pnl + self.commission_per_lot / 2.0
                    open_positions[pair] = None
        
        # Update final equity record
        if portfolio_equity:
            portfolio_equity[-1]["Equity"] = current_cash
            portfolio_equity[-1]["Cash"] = current_cash
            portfolio_equity[-1]["UnrealizedPnL"] = 0.0
            
        trades_df = pd.DataFrame(trades)
        equity_df = pd.DataFrame(portfolio_equity)
        
        return trades_df, equity_df
