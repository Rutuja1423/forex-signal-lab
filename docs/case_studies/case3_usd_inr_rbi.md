# Case Study 3: USD/INR RBI Intervention & Managed Ranges (2023-2024)

## Executive Summary
This case study explores the managed currency regime of the Indian Rupee (INR) against the US Dollar (USD), driven by the **Reserve Bank of India (RBI)** interventions. We analyze how central bank market participation alters currency volatility distributions, suppresses trends, and how our trading models adapted from trend-following to mean-reversion.

---

## 1. Macroeconomic Context: Managed Float & Inflation Protection
Unlike EUR/USD or GBP/USD, which are free-floating currencies, the RBI operates a **managed float** policy for the USD/INR pair. The RBI actively intervenes in both spot and derivative markets to:
- Prevent rapid INR depreciation, which increases import costs (such as crude oil) and fuels domestic inflation.
- Protect export competitiveness by preventing excessive INR appreciation.
- Maintain foreign exchange reserves (accumulating over $640 billion in 2024).

This intervention compressed USD/INR hourly volatility to an annualized **3.5% - 4.5%**, compared to 8%-12% for major pairs.

```
       Upper Intervention Barrier (RBI Selling USD): 83.50 INR
               ▲
               │  [TIGHT MANAGED RANGE]
               ▼
       Lower Intervention Barrier (RBI Buying USD): 82.80 INR
```

---

## 2. Quantitative Regime Shift: Curing "Trend-Following Whip"
Under a managed float, standard trend-following strategies (EMA crossovers, MACD) suffer from severe whipsawing:
- A minor break above the range triggers a BUY signal.
- The RBI steps in, selling USD, causing a sudden reversion.
- The strategy closes the LONG position at a loss and opens a SHORT, only for the range boundary to support the price.

### Mean-Reversion Adaptations
During this regime, our signal engines adapted by relying heavily on:
1. **Bollinger Bands (%B)**: Trading reversals when %B exceeded $1.0$ (overbought) or fell below $0.0$ (oversold).
2. **RSI (14)**: Utilizing a wider boundary (75/25) to capture short-term exhaustions at range extremes.

### Reinforcement Learning Agent Behavior
Our **PPO RL Agent** trained on USD/INR successfully learned the RBI intervention boundaries. The policy developed a clear pattern:
- **Shorting USD** as the rate approached $83.50$ (predicting RBI intervention).
- **Buying USD** as it neared $82.90$ (RBI support).

```
Strategy Performance Comparison (USD/INR Range-Bound)
-----------------------------------------------------
MA Crossover Return:            -$4,250 (Whip losses)
Bollinger Bands Return:         +$6,820 (Mean-reverting gains)
RL PPO Agent Return:            +$8,150 (Adaptive boundary capture)
```

---

## 3. Risk Management & Position Sizing Lessons
1. **Liquidity Shocks**: The risk in managed currencies is "gap risk." If a central bank exhausts reserves, the currency can experience a massive de-pegging event.
2. **Kelly Sizing Adjustment**: Due to suppressed volatility, standard Kelly sizing allocates massive leverage to range-bound trades. We apply a **Hard Margin Cap (15%)** to prevent catastrophic losses in the event of an RBI policy shift or peg abandonment.
