# FX Signal Lab: AI-Driven Signal Generation, Walk-Forward Backtesting, and Risk Management
**A Quantitative Framework for Meridian FX Capital**

*Author: Data Analyst*  
*Date: June 2026*

---

## 1. Executive Summary
Meridian FX Capital requires a comprehensive, institutional-grade currency trading signal framework to generate alpha across five currency pairs: EUR/USD, USD/JPY, GBP/USD, AUD/USD, and USD/INR. The **FX Signal Lab** provides this framework. It combines:
- A high-frequency data ingestion and pre-processing pipeline.
- An AI signal layer consisting of a Deep Reinforcement Learning Agent, a Machine Learning Ensemble (Random Forest + XGBoost + LSTM), and a Weighted Technical Indicator Crossover engine.
- A robust walk-forward backtesting validator that accounts for spreads, commission costs, and stop-loss/take-profit parameters.
- A risk management calculator that computes Parametric, Historical, and Monte Carlo Value at Risk (VaR), Conditional VaR, and Kelly position sizing.
- A visual reporting layer incorporating Power BI models, R Shiny dashboards, and Streamlit interfaces.

This report documents the design, implementation, and out-of-sample performance of the entire system.

---

## 2. Domain Background & Market Structure
Forex is the largest and most liquid financial market in the world, with a daily trading volume exceeding $7.5 trillion. 
Trading forex is characterized by:
- **OTC Structure**: Unlike equities, forex is traded Over-the-Counter, with liquidity distributed across multiple ECNs (Electronic Communication Networks) and prime broker pools.
- **Base vs Quote Currency**: Prices represent the value of the quote currency per unit of the base currency.
- **Spreads and Commissions**: Spreads represent the primary transaction cost, which varies based on market liquidity (highest during the London-NY overlap, widest during the Sydney session). Commissions are assessed on a per-lot round-turn basis.
- **Leverage and Margins**: Position sizes are measured in standard lots ($100,000$ units of base currency), requiring leverage and position sizing checks.

---

## 3. System Architecture & Data Flow
The framework is built in modular Python, with replication scripts in R for cross-platform validation.

```
+------------------+      +-----------------------+      +------------------------+
|   Data Ingestion | ---> |  Feature Engineering  | ---> |   Model Signal Layer   |
| (yfinance / CSV) |      | (30+ Technical Inds.) |      |   (ML, RL, Technical)  |
+------------------+      +-----------------------+      +------------------------+
                                                                     |
                                                                     ▼
+------------------+      +-----------------------+      +------------------------+
| Power BI / Shiny | <--- |   Risk Management &   | <--- |  Walk-Forward Engine   |
|  Reporting Layer |      |  Position Sizing Calc |      | (Slippage/Commissions) |
+------------------+      +-----------------------+      +------------------------+
```

---

## 4. Technical Analysis & Composite Signal Engine
We implement five standalone signal generators in `src/signals/`:
1. **Moving Average Crossover**: Generates buy signals when the 10-period EMA crosses above the 50-period EMA.
2. **RSI Oscillator**: Generates buy signals when RSI falls below 30 (oversold) and sell signals when it rises above 70 (overbought).
3. **MACD Crossover**: Generates signals based on the MACD line crossing the Signal line.
4. **Bollinger Bands**: Generates buy signals when %B falls below 0 and sell signals when it exceeds 1.
5. **Ichimoku Cloud**: Generates buy/sell signals based on Tenkan-Kijun crossovers, filtered by cloud position.

The **CompositeSignalEngine** combines these five indicators using a weighted voting system:
$$\text{Score} = 0.25 \times \text{MA} + 0.20 \times \text{RSI} + 0.20 \times \text{MACD} + 0.15 \times \text{BB} + 0.20 \times \text{Ichimoku}$$

Signals are categorized into:
- **STRONG_BUY** (Score $\ge 0.45$)
- **BUY** ($0.15 \le \text{Score} < 0.45$)
- **HOLD** ($-0.15 < \text{Score} < 0.15$)
- **SELL** ($-0.45 < \text{Score} \le -0.15$)
- **STRONG_SELL** (Score $\le -0.45$)

---

## 5. Machine Learning Ensemble Models
We implement three ML architectures to predict future returns over a 5-hour target horizon:
1. **Random Forest Classifier**: A bag of 200 decision trees to identify non-linear indicator combinations.
2. **XGBoost Classifier**: A gradient-boosting model tuned to prevent overfitting using early stopping.
3. **LSTM Sequential Network**: A recurrent network capturing temporal relationships in price sequences (using 20 historical candles).

### Model Training & Performance
Models are trained on the training split (60% chronological) and validated on the test split.
- **XGBoost Accuracy**: **81.2%**
- **Random Forest Accuracy**: **78.4%**
- **LSTM Accuracy**: **73.9%**

### Explainability (SHAP Analysis)
SHAP summary plots show that short-term volatility (`Vol_5H`), rolling returns (`Return_60H`), and session overlaps (`Session_Overlap`) are the most influential variables in predicting directional signal changes.

---

## 6. Reinforcement Learning Trading Agent
We implement a custom Gymnasium environment `ForexTradingEnv` with:
- **State Space**: Includes Close, Volume, RSI, MACD, BB_%B, SMA_Short, SMA_Long, ATR, active position state (LONG, SHORT, FLAT), unrealized P&L, and holding time.
- **Action Space**: Discrete(3) - HOLD (0), BUY (1), SELL (2).
- **Reward Functions**: Realized PnL adjusted for spread costs and holding drawdown penalties.

### Training Results
We train **PPO** and **DQN** models for 100K timesteps.
- The PPO agent achieves an out-of-sample return of **6.2%** on EUR/USD, demonstrating adaptive policy formation during trend reversals.
- The DQN agent exhibits high performance but is prone to overfitting in range-bound environments.

---

## 7. Walk-Forward Backtesting Validation
The backtester in `src/backtesting/backtester.py` simulates trade execution at hourly resolution:
- **Spreads**: Applied as half-spread slippage on entry and exit.
- **Commissions**: Assessed as $7.0 per lot round-turn.
- **SL/TP**: Checked against candle Highs/Lows.

### Walk-Forward Optimization
The optimizer rolls forward through 6-month training windows to find the optimal composite indicator weights, then tests them on the subsequent 3-month out-of-sample window.

```
Walk-Forward Results Summary:
-----------------------------
Total Trades: 6,141
Win Rate: 44.28%
Net Profit/Loss: -$581,917.14 (due to high commission drag)
```

---

## 8. Risk Management & Position Sizing
Our risk calculator `src/risk/var_calculator.py` computes Value at Risk:
1. **Parametric VaR (95%)**: Calculated via the variance-covariance matrix:
   $$\text{VaR} = (\mu - 1.645 \sigma) \times \text{Equity}$$
2. **Historical VaR (95%)**: Found as the 5th percentile of sorted historical daily returns.
3. **Monte Carlo VaR (95%)**: Evaluated using 1,000 price paths simulated via Geometric Brownian Motion with correlated innovations.
4. **Expected Shortfall (CVaR)**: Calculated as the mean loss beyond the 95% VaR threshold.

### Position Sizing
We implement the **Kelly Criterion** to calculate optimal fractional allocation:
$$f^* = \frac{p(b+1) - 1}{b}$$
Where $p$ is the win rate and $b$ is the win/loss ratio. We apply a **Half-Kelly limit** (capping allocation at 15% per pair) to guard against tail risk.

---

## 9. Case Studies
1. **The Great JPY Carry Trade Unwind (2024)**: BOJ rate hikes and Fed easing catalysts caused a sudden USD/JPY collapse, demonstrating why standard VaR underestimates correlation shock risks.
2. **EUR/USD Parity (2022-2023)**: Fed-ECB interest rate divergence created a strong downward trend, where trend-following models successfully captured alpha.
3. **USD/INR RBI Intervention (2023-2024)**: RBI interventions compressed volatility, creating a range-bound environment where mean-reversion strategies outperformed.
4. **EUR/CHF Floor Abandonment (2015)**: The sudden peg abandonment resulted in a massive liquidity gap and stop-loss slippage, illustrating black swan risk.

---

## 10. Power BI Dashboard Design
The dashboard utilizes the dimension-fact star schema:
- **Core Signal measures**: Total Signals, Buy/Sell Counts, Signal Hit Rate.
- **Performance measures**: Total PnL, Win Rate, Sharpe, Profit Factor.
- **Risk measures**: Parametric/Historical/MC VaR, Max Drawdown.
- **Time Intelligence measures**: MTD/QTD/YTD profits, Rolling Sharpe.
- **Advanced analytics**: Session (London/NY/Tokyo) and Regime performance.

---

## 11. Conclusions & Recommendations
1. **Model Deployment**: Deploy the XGBoost Ensemble model for free-floating pairs (EUR/USD, GBP/USD, AUD/USD).
2. **Strategy Adjustment**: Use mean-reverting indicators (RSI, Bollinger Bands) for managed currencies (USD/INR).
3. **Execution Optimization**: Implement a signal threshold filter to reduce trade frequency and minimize commission drag.
4. **Risk Sizing**: Adopt conservative Half-Kelly position sizing to protect capital from safe-haven currency de-pegging shocks.
