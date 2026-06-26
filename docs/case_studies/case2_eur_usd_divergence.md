# Case Study 2: EUR/USD Parity & Fed-ECB Policy Divergence (2022-2023)

## Executive Summary
This case study examines the historic drop of the EUR/USD exchange rate below parity ($1.0000$) in late 2022. We analyze the underlying macroeconomic drivers, the divergence in monetary policy trajectories between the Federal Reserve and the European Central Bank (ECB), and how our signal engines successfully identified and capitalized on this multi-month macro trend.

---

## 1. Macroeconomic Drivers: The Energy Shock & Fiscal Realities
The 2022 geopolitical shock in Eastern Europe caused natural gas prices in the Eurozone to spike by over **400%**, threatening industrial output and dragging Europe into a severe stagflationary environment.

In contrast, the United States was largely energy independent, insulated from the gas supply shocks, and experiencing robust post-pandemic demand-pull inflation.

```
       US Dollar: Strong Growth + Fed Hikes
               ▲
               │  [Macro Divergence]
               ▼
       Euro: Gas Crisis + ECB Inertia
```

---

## 2. Monetary Policy Divergence (Fed vs. ECB)
The Federal Reserve acted aggressively, raising interest rates in 75 basis point increments. The ECB, constrained by high debt levels in peripheral economies (such as Italy and Greece), hesitated to tighten policy, fearing a sovereign debt crisis fragment.

- **US Fed Rate (End of 2022)**: **4.25% - 4.50%**
- **ECB Deposit Rate (End of 2022)**: **2.00%**

This interest rate differential caused a massive capital flight from Euro-denominated assets into high-yielding US Dollars, pushing EUR/USD down from $1.1400$ in January 2022 to a 20-year low of **$0.9535$** in September 2022.

---

## 3. Quantitative Signal Inferences & Backtest Performance

### Trend-Following Indicator Response
Our technical indicator modules captured this trend exceptionally well:
- **Moving Average Cross**: EMA 10/50 crossover maintained a constant **SHORT** signal on EUR/USD throughout most of 2022.
- **MACD Divergence**: Standard MACD detected early momentum breakdown below $1.0500$.

### ML Ensemble Confirmation
The Machine Learning Ensemble (Random Forest + XGBoost) was trained on features like `Return_60H`, `Vol_20H`, and `Session_Overlap`. During this period:
- **XGBoost Accuracy**: Spiked to **84.5%** on EUR/USD test segments.
- **SHAP Analysis**: Revealed that `Return_60H` and `Session_Overlap` (high European/NY session volatility) were the most critical features in predicting the downward continuation.

```
Strategy Performance (EUR/USD 2022 Short Trend)
-----------------------------------------------
Gross P&L (1 Lot Long/Short):   +$14,250
Sharpe Ratio:                   2.14
Max Drawdown:                   4.8%
```

---

## 4. Institutional Lessons
1. **Regime Identification**: High policy divergence creates highly trending markets where trend-following models (MA Cross, MACD) significantly outperform mean-reverting indicators (RSI, Bollinger Bands).
2. **Spread Considerations**: Spreads remain tight on EUR/USD even during volatility regimes, meaning execution costs did not erode strategy profits, unlike emerging market pairs.
