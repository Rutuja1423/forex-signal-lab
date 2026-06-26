# Case Study 4: Swiss National Bank (SNB) EUR/CHF Floor Abandonment (2015)

## Executive Summary
On January 15, 2015, the **Swiss National Bank (SNB)** shocked global financial markets by abandoning its exchange rate floor of **1.20 Swiss Francs per Euro**. This case study examines this classic "Black Swan" event, its impact on currency execution systems, and why standard risk management models (such as Historical VaR) failed to warn of the impending catastrophe.

---

## 1. Macroeconomic Context: The Safe-Haven CHF & The EUR Floor
During the Eurozone sovereign debt crisis (2010-2012), capital flooded into Switzerland, which was seen as a safe haven. This intense demand caused the Swiss Franc (CHF) to appreciate rapidly, damaging Swiss exporters.

To counter this, on **September 6, 2011**, the SNB declared it would buy unlimited quantities of foreign currency to maintain a minimum exchange rate floor of **1.20 CHF per EUR**.

```
       EUR/CHF Exchange Rate: 1.2000 (Hard Floor maintained by SNB)
       ────────────────────────────────────────────────────────────
       [SNB Printing CHF / Buying EUR to defend floor]
```

For over three years, this floor held. EUR/CHF traded in an artificially compressed range just above $1.2000$.

---

## 2. The De-Pegging Shock: January 15, 2015
Realizing that defending the peg was becoming unsustainably expensive due to the ECB's impending Quantitative Easing (QE) program (which would force the SNB to buy billions of depreciating Euros), the SNB abruptly announced the removal of the 1.20 floor.

### Market Impact
The effect was immediate and catastrophic:
- EUR/CHF dropped from $1.2010$ to a low of **$0.8500$** within minutes (an appreciation of ~30% for the Franc).
- Liquidity vanished completely. Bid-ask spreads widened from 1-2 pips to over **2,000 pips**.
- Stop-loss orders failed to execute near $1.2000$. Many were filled at $1.0000$ or lower, causing massive slippage losses.
- Leading retail brokers (such as Alpari UK) went bankrupt, and several macro hedge funds suffered total capital depletion.

---

## 3. Quantitative Risk Modeling Failure: The VaR Trap

### The Historical VaR Failure
Under standard risk setups, Value at Risk (VaR) is calculated using a rolling window of historical returns (e.g. 252 days). Because the SNB had successfully pegged the currency at $1.20$, the daily volatility of EUR/CHF was near zero for three years.
Consequently:
- Historical VaR models calculated that the maximum 10-day loss was less than **0.2%** of capital.
- The actual 10-day loss on January 15 was **30%** (a 150-standard-deviation event under normal models).

```
EUR/CHF Risk Profile (Jan 2015)
-------------------------------
Calculated Historical VaR (95%): -0.12%
Actual Realized Return:         -30.00%
Standard Deviation Multiplier:   150x (Statistical Impossibility)
```

---

## 4. Institutional Lessons & Risk Management Upgrades
1. **Extreme Stress Scenarios**: Risk models must incorporate structural break scenarios (like peg abandonment) that bypass historical return distributions.
2. **Stop Loss Limitations**: Stop losses are not guaranteed exit points in liquidity crises. Position sizing must assume worst-case slippage.
3. **No Risk-Free Trades**: Suppressed volatility in pegged markets is a form of "stored risk" rather than a lack of risk.
