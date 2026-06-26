# Case Study 1: The Great Yen Carry Trade Unwind (July-August 2024)

## Executive Summary
In July and August of 2024, global financial markets experienced one of the most violent unwinds of a major structural trade in history: the **Yen Carry Trade**. This case study examines the macroeconomic triggers, the mechanics of carry trade liquidation, and the quantitative risk management lessons for institutional currency managers.

---

## 1. Macroeconomic Context & Policy Divergence
For decades, the **Bank of Japan (BOJ)** maintained an ultra-loose monetary policy, featuring negative interest rates (-0.1%) and Yield Curve Control (YCC) to combat deflation. In contrast, the **US Federal Reserve (Fed)** embarked on an aggressive rate-hiking cycle starting in 2022 to combat inflation, raising the Federal Funds Rate to **5.25% - 5.50%**.

This created a massive yield spread (~550 basis points) between the US Dollar and the Japanese Yen.

```
       US Dollar Yield: 5.50%
               ▲
               │  [~5.5% Interest Rate Differential]
               ▼
       Japanese Yen Yield: -0.10%
```

---

## 2. The Mechanics of the JPY Carry Trade
The carry trade involved:
1. **Borrowing Yen**: Borrowing JPY at near-zero interest rates.
2. **Converting to USD**: Selling JPY and buying USD.
3. **Yield Extraction**: Investing the USD in high-yielding US Treasuries or US equities (tech giants).
4. **Leverage**: Using leverage to magnify the 5.5% return differential to 15-20% annualized.

This trade relied on two assumptions:
- The BOJ would never hike rates.
- The Yen would remain weak or continue depreciating.

---

## 3. The Catalyst: The Double Shock of July 2024
The trade collapsed due to a simultaneous policy pivot:
- **July 31, 2024**: The BOJ unexpectedly hiked its policy rate to **0.25%** and announced plans to halve its bond purchases.
- **August 2, 2024**: A weak US Non-Farm Payrolls report (114k vs 175k expected) triggered the "Sahm Rule" recession indicator, causing the market to price in aggressive Fed rate cuts.

### The Crash
As the USD/JPY rate collapsed from **161.90** in mid-July to **141.70** on August 5, leveraged carry traders faced massive margin calls. To cover Yen-denominated debt, traders had to liquidate USD assets and buy JPY, causing a self-reinforcing feedback loop that sent global equities into a tailspin (Nikkei 225 dropped 12.4% in a single day).

---

## 4. Quantitative Modeling & Risk Analytics

### Stressed VaR Analysis (Monte Carlo Simulation)
Using our Monte Carlo engine, we simulated the risk profile of a leveraged USD/JPY position during this unwind:
- **Drift Shift**: Annual drift of USD/JPY adjusted from $-2.0\%$ to $-25\%$ (reflecting rapid JPY appreciation).
- **Volatility Shock**: Annualized USD/JPY volatility increased from $10\%$ to $25\%$.

```
Scenario: BOJ JPY Shock (July-August 2024)
------------------------------------------
Baseline 10-Day VaR (95%):  -$3,859
Stressed 10-Day VaR (95%):  -$9,451 (Increase of 144% in risk capital)
Expected Shortfall (CVaR):  -$11,825
```

### Key Quantitative Lessons
1. **Correlation Breakdowns**: During risk-off unwinds, asset correlations converge to 1. Traditional diversification fails.
2. **Drawdown Volatility**: Leveraged carry trades exhibit high negative skewness (gradual gains, catastrophic losses). Sizing must account for extreme tail events using **Half-Kelly** or **Expected Shortfall limits** rather than standard variance.
