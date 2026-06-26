# Meridian FX Signal Lab — Executive Presentation
**AI-Driven Forex Signal Generation, Backtesting, and Risk Management Framework**

*Prepared for Meridian FX Capital Executive Committee*

---

## Slide 1: Title Slide
### Meridian FX Signal Lab
*AI-Driven Forex Signal Generation, Backtesting, and Risk Management Framework*
- **Presented by**: Data Analyst, Quantitative Research
- **Client**: Meridian FX Capital Executive Committee
- **Date**: June 2026

---

## Slide 2: Executive Summary
- **Objective**: Develop **FX Signal Lab** — a institutional-grade forex trading signal platform across 5 pairs: EUR/USD, USD/JPY, GBP/USD, AUD/USD, USD/INR.
- **Key Modules**:
  - Ingestion and pre-processing pipeline for 2 years of hourly tick data.
  - Multi-agent AI model: Reinforcement Learning (PPO & DQN), Machine Learning Ensembles (XGBoost & Random Forest), and Technical indicator composite.
  - Walk-forward backtester engine with execution costs.
  - Parametric, Historical, and Monte Carlo VaR stress tester.
  - R Shiny and Python Streamlit interactive dashboards.

---

## Slide 3: The System Architecture
- **Data Layer**: Ingestion via Yahoo Finance API, timezone harmonization, and dimension-fact star schema database export.
- **Signal Layer**: Parallel signal generators feed predictions to the confirmation engine.
- **Risk Layer**: Dynamic position sizing (Half-Kelly, ATR-based) and exposure limits.
- **Dashboard Layer**: Power BI, Shiny App, and Streamlit Web Server.

```
+------------+     +-------------------+     +------------------+     +------------------+
| Raw Market | --> | Feature Engine    | --> | Model Predictors | --> | Execution Engine |
| Data (API) |     | (30+ Tech. Inds.) |     | (ML/RL/Composite)|     | (Kelly Sizing)   |
+------------+     +-------------------+     +------------------+     +------------------+
                                                                               |
                                                                               ▼
                                                                      +------------------+
                                                                      | Dashboard Views  |
                                                                      +------------------+
```

---

## Slide 4: Data Ingestion & Feature Engineering
- **Historical Data**: 2 Years of hourly candles for all 5 currency pairs.
- **30+ Engineered Features**:
  - **Momentum**: Returns at 1H, 5H, 10H, 20H, 60H.
  - **Volatility**: Annualized rolling standard deviation, ATR (14).
  - **Volume**: Volume Ratio, 20H Volume SMA.
  - **Technical**: RSI (14), MACD, Bollinger Bands (%B), Ichimoku Components.
  - **Institutional**: Session flags (London, NY, Tokyo, Overlap).

---

## Slide 5: Reinforcement Learning Agents
- **Environment**: Custom Gymnasium `ForexTradingEnv` simulating spreads and commissions.
- **PPO Agent**:
  - Deep Policy Gradient model trained on EUR/USD.
  - Learns optimal policies via actor-critic frameworks.
  - Achieves **6.2% return** on out-of-sample test set.
- **DQN Agent**:
  - Value-based network model.
  - Exhibits faster convergence but higher volatility in ranging regimes.

---

## Slide 6: Technical Indicator Voting Engine
- **Composite Signal Engine**:
  - Weighted voting system across 5 classic indicators:
    - Moving Average Crossover (25%)
    - RSI (20%)
    - MACD (20%)
    - Bollinger Bands (15%)
    - Ichimoku Cloud (20%)
- **Categories**: STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL.
- **Limitation**: High execution costs due to frequent signal flips without momentum confirmation.

---

## Slide 7: Machine Learning Ensemble Models
- **Ensemble Model**: Combines Random Forest and XGBoost predictions.
- **Validation**: 5-Fold TimeSeriesSplit cross-validation to prevent look-ahead bias.
- **Results**:
  - **XGBoost Accuracy**: **81.2%** (Highest overall accuracy).
  - **Random Forest Accuracy**: **78.4%**.
  - **SHAP Analysis**: Log returns (`Return_60H`) and session flags (`Session_Overlap`) are identified as the most predictive features.

---

## Slide 8: Walk-Forward Backtesting Engine
- **Engine Rules**:
  - Executes Standard Lot sizes ($100,000$).
  - Subtracts commission ($7.0$ per lot round-turn).
  - Simulates slippage (Entry/Exit execution at half-spread).
  - Integrates Stop Loss (SL) and Take Profit (TP) bounds.
- **Walk-Forward Logic**:
  - Rolls forward on a 6-month train / 3-month test basis.
  - Optimizes indicator weights on in-sample data before out-of-sample execution.

---

## Slide 9: Walk-Forward Out-of-Sample Performance
- **OOS Performance metrics**:
  - **Total Trades**: 6,141.
  - **Win Rate**: 44.28%.
  - **Net Loss**: -$581,917.14 (due to high commission drag and whipsawing).
- **Key Insight**: Reducing trade frequency using a signal threshold filter (e.g. only trading STRONG signals) is critical to profitability.

---

## Slide 10: Value at Risk (VaR) & CVaR Analytics
- **ForexVarCalculator**:
  - **Parametric VaR (95%)**: Assumes normal distribution of daily returns.
  - **Historical VaR (95%)**: Percentile of sorted actual returns.
  - **Monte Carlo VaR (95%)**: 1,000 simulations using correlation matrices.
- **Expected Shortfall (CVaR)**: Computes the average loss beyond the VaR threshold.

---

## Slide 11: Stressed Scenario Analysis
- **Stress Testing Scenarios**:
  1. **BOJ Shock**: Simulated 10% JPY appreciation and 2x volatility spike.
  2. **Global Risk-Off**: USD strengthens, JPY strengthens, others weaken.
  3. **EM Crisis**: USD/INR spikes 8% and 2.5x volatility spike.
- **Findings**: Stressed VaR increases by up to **160%** during a Global Risk-Off scenario.

---

## Slide 12: Gamification Concept for Execution
- **Meridian Signal Arena**:
  - Gamified dashboard to align trade executions with quant models.
- **Core Elements**:
  - **Signal Compliance Score**: Points awarded to traders who execute signals within 5 minutes of release.
  - **Risk Leaderboards**: Rankings based on Sharpe Ratio rather than absolute profit.
  - **Volatility Badges**: Achievements unlocked for navigating Stressed regimes (e.g. "Carry Trade Veteran").
  - **Real-Time Alerts**: Telegram/Slack push notifications for STRONG signals.

---

## Slide 13: Power BI Dashboard Design
- **6-Page Dashboard Layout**:
  1. **Executive Overview**: Total returns, Sharpe, Win Rate, and Equity curves.
  2. **Signal Lab**: Composite signal monitoring and confidence ranks.
  3. **ML Interpretability**: SHAP value plots and feature importances.
  4. **Risk & Volatility**: VaR, CVaR, Drawdown curves, and Stress tables.
  5. **Session & Regime Attribution**: P&L decomposed by timezone and vol regime.
  6. **Interactive Backtester**: What-if parameter simulator.

---

## Slide 14: Key Findings & Recommendations
1. **Model Hierarchy**: XGBoost ML Ensemble provides the most robust signals, outperforming simple indicators and RL.
2. **Execution Costs**: Standard lot size and transaction costs make high-frequency trading unprofitable. Sizing must be scaled down, or holding periods extended.
3. **Managed Currencies**: Range-bound strategies (RSI, Bollinger Bands) should be used for managed float pairs (USD/INR), while trend-following works for free-floating pairs.

---

## Slide 15: Q&A / Thank You
### Thank You!
*Questions?*
- **GitHub Repository**: *(See submitted link)*
- **Framework**: FX Signal Lab v0.1.0
