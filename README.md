# FX Signal Lab: AI-Driven Forex Trading Signal Generation, Backtesting & Risk Management

An institutional-grade, multi-asset Forex trading signal framework that combines **Machine Learning ensembles**, **Deep Reinforcement Learning agents**, and **Technical Indicator voting engines** with a rigorous walk-forward backtesting validator and comprehensive risk management analytics.

| | |
|---|---|
| **Author** | `<Your Name>` |
| **Date** | June 2026 |
| **Project** | Forex Trading Signal AI Agent Platform |
| **Version** | 0.1.0 |
| **Language** | Python 3.10+, R 4.0+ |
| **Assessment** | Data Analyst – Capstone Project 3 |

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Data Pipeline](#1-data-pipeline)
  - [2. Signal Generation](#2-signal-generation)
  - [3. ML Model Training](#3-ml-model-training)
  - [4. RL Agent Training](#4-rl-agent-training)
  - [5. Backtesting & Walk-Forward Optimization](#5-backtesting--walk-forward-optimization)
  - [6. Risk Analytics](#6-risk-analytics)
  - [7. Dashboards](#7-dashboards)
- [R Replication](#r-replication)
- [Power BI Dashboard](#power-bi-dashboard)
- [Excel Validation](#excel-validation)
- [Testing](#testing)
- [Documentation](#documentation)
- [Currency Pairs](#currency-pairs)
- [Technologies Used](#technologies-used)

---

## Overview

**FX Signal Lab** is a comprehensive quantitative framework for generating, validating, and risk-managing Forex trading signals across five major and emerging market currency pairs. The project demonstrates end-to-end data science competencies including:

- High-frequency data ingestion and preprocessing
- Feature engineering with 30+ technical indicators
- Supervised ML classification (Random Forest, XGBoost, LSTM)
- Deep Reinforcement Learning (PPO, DQN) with custom Gymnasium environments
- Walk-forward backtesting with realistic execution costs (spreads, commissions, slippage)
- Portfolio risk management (VaR, CVaR, Monte Carlo simulation, stress testing)
- Interactive dashboards in Streamlit (Python), R Shiny, and Power BI

---

## Key Features

| Module | Description |
|--------|-------------|
| **Data Pipeline** | Automated fetching of 2 years of hourly OHLCV data via Yahoo Finance with simulated spreads and volumes |
| **Feature Engineering** | 30+ indicators: SMAs, EMAs, RSI, MACD, Bollinger Bands, Ichimoku Cloud, ATR, session flags, volatility regimes |
| **Composite Signal Engine** | Weighted voting system combining 5 technical indicators into STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL categories |
| **ML Ensemble** | Soft-voting ensemble of Random Forest (78.4%), XGBoost (81.2%), and LSTM (73.9%) classifiers |
| **SHAP Explainability** | Feature importance analysis via SHAP values for model interpretability |
| **RL Trading Agents** | Custom Gymnasium environment with PPO and DQN agents, multiple reward functions (PnL, Sharpe, drawdown-penalized) |
| **Walk-Forward Backtester** | Rolling 6-month train / 3-month test optimization with spread slippage, commissions, and SL/TP execution |
| **Risk Management** | Parametric, Historical, and Monte Carlo VaR; CVaR (Expected Shortfall); Kelly Criterion position sizing |
| **Stress Testing** | BOJ shock, Global Risk-Off, and EM Crisis scenario simulations |
| **Power BI** | Dimension-fact star schema with 7 DAX measure files across signals, performance, risk, and time intelligence |
| **R Replication** | Full R replication of signal generation, ML models, Monte Carlo simulation, and Shiny dashboard |
| **Streamlit Dashboard** | 4-page interactive dashboard with equity curves, signal overlays, risk analytics, and performance attribution |

---

## System Architecture

```
+------------------+      +-----------------------+      +------------------------+
|   Data Ingestion | ---> |  Feature Engineering  | ---> |   Model Signal Layer   |
| (yfinance / CSV) |      | (30+ Technical Inds.) |      |   (ML, RL, Technical)  |
+------------------+      +-----------------------+      +------------------------+
                                                                     |
                                                                     v
+------------------+      +-----------------------+      +------------------------+
| Power BI / Shiny | <--- |   Risk Management &   | <--- |  Walk-Forward Engine   |
|  Reporting Layer |      |  Position Sizing Calc |      | (Slippage/Commissions) |
+------------------+      +-----------------------+      +------------------------+
```

---

## Project Structure

```
forex-signal-lab/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── setup.py                           # Package installation config
├── .gitignore                         # Git exclusion rules
│
├── src/                               # Core Python source code
│   ├── data/                          # Data pipeline
│   │   ├── fetcher.py                 # Yahoo Finance data downloader
│   │   ├── preprocessor.py            # Data cleaning and splitting
│   │   ├── feature_engineering.py     # 30+ technical indicator calculator
│   │   └── create_star_schema.py      # Power BI dimension-fact schema generator
│   ├── signals/                       # Signal generators
│   │   ├── moving_average.py          # SMA/EMA crossover signals
│   │   ├── rsi.py                     # RSI overbought/oversold signals
│   │   ├── macd.py                    # MACD crossover signals
│   │   ├── bollinger.py              # Bollinger Band %B signals
│   │   ├── ichimoku.py               # Ichimoku Cloud crossover signals
│   │   └── composite.py              # Weighted voting composite engine
│   ├── ml/                            # Machine Learning models
│   │   ├── random_forest.py           # Random Forest classifier
│   │   ├── xgboost_model.py           # XGBoost classifier
│   │   ├── lstm_model.py              # LSTM sequential network
│   │   ├── ensemble.py                # Soft-voting ensemble predictor
│   │   ├── explainability.py          # SHAP analysis
│   │   └── utils.py                   # Feature columns and data prep utilities
│   ├── rl/                            # Reinforcement Learning
│   │   ├── forex_env.py               # Custom Gymnasium trading environment
│   │   ├── ppo_agent.py               # PPO agent training script
│   │   ├── dqn_agent.py               # DQN agent training script
│   │   └── reward_functions.py        # PnL, Sharpe, and drawdown reward functions
│   ├── backtesting/                   # Backtesting engine
│   │   ├── backtester.py              # Multi-pair execution simulator
│   │   ├── metrics.py                 # Performance metrics calculator
│   │   └── walk_forward.py            # Walk-forward optimization engine
│   └── risk/                          # Risk management
│       ├── var_calculator.py          # Parametric, Historical, Monte Carlo VaR
│       ├── monte_carlo.py             # Correlated GBM path simulation engine
│       ├── position_sizing.py         # Kelly Criterion and ATR-based sizing
│       └── performance_attribution.py # P&L attribution by pair/strategy/session
│
├── tests/                             # Unit tests (pytest)
│   ├── test_signals.py                # Signal generator tests
│   ├── test_backtester.py             # Backtester and metrics tests
│   └── test_risk.py                   # VaR, position sizing, attribution tests
│
├── notebooks/                         # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_generation.ipynb
│   ├── 03_ml_training.ipynb
│   ├── 04_rl_training.ipynb
│   ├── 05_backtesting.ipynb
│   ├── 06_risk_analytics.ipynb
│   └── 07_final_analysis.ipynb
│
├── r_code/                            # R programming replication
│   ├── install_packages.R             # R dependency installer
│   ├── signal_generation.R            # Technical indicator signals in R
│   ├── ml_models.R                    # Random Forest & XGBoost in R
│   ├── monte_carlo.R                  # Monte Carlo VaR engine in R
│   └── shiny_app/
│       └── app.R                      # R Shiny interactive dashboard
│
├── powerbi/                           # Power BI assets
│   ├── data_model/                    # Star schema CSV exports
│   │   ├── dim_currency_pair.csv
│   │   ├── dim_date.csv
│   │   ├── dim_strategy.csv
│   │   ├── dim_time.csv
│   │   ├── fact_market_data.csv
│   │   ├── fact_signals.csv
│   │   └── fact_trades.csv
│   └── dax_measures/                  # DAX measure definitions
│       ├── 01_core_signal_measures.dax
│       ├── 02_performance_measures.dax
│       ├── 03_risk_measures.dax
│       ├── 04_time_intelligence.dax
│       ├── 05_pair_analysis.dax
│       ├── 06_strategy_measures.dax
│       └── 07_advanced_analytics.dax
│
├── excel/                             # Excel validation
│   └── validation_workbook.xlsx
│
├── visualizations/                    # Output visualizations and dashboards
│   ├── dashboard.py                   # Streamlit interactive dashboard
│   ├── shap_summary_*.png            # SHAP feature importance plots
│   └── *.csv                          # Walk-forward results and attribution data
│
├── docs/                              # Documentation
│   ├── report/
│   │   └── forex_signal_report.md     # Detailed project report
│   ├── presentation/
│   │   └── final_presentation.md      # 15-slide executive presentation
│   └── case_studies/                  # Real-world FX case studies
│       ├── case1_jpn_carry_unwind.md
│       ├── case2_eur_usd_divergence.md
│       ├── case3_usd_inr_rbi.md
│       └── case4_eur_chf_floor.md
│
└── data/                              # Data directory (generated; not in repo)
    ├── fetched/                       # Raw hourly OHLCV data
    └── processed/                     # Cleaned, split, and feature-engineered data
```

---

## Installation

### Prerequisites
- Python 3.10+
- R 4.0+ (for R replication modules)
- Power BI Desktop (for dashboard visualization)

### Python Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/forex-signal-lab.git
cd forex-signal-lab

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### R Setup

```R
# Run the R package installer
source("r_code/install_packages.R")
```

---

## Usage

### 1. Data Pipeline

```bash
# Fetch 2 years of hourly forex data from Yahoo Finance
python src/data/fetcher.py

# Clean and split into train/val/test sets
python src/data/preprocessor.py

# Generate 30+ technical indicators
python src/data/feature_engineering.py

# Create Power BI star schema (dimension and fact tables)
python src/data/create_star_schema.py
```

### 2. Signal Generation

```bash
# Generate composite technical signals across all pairs
python src/signals/composite.py
```

### 3. ML Model Training

```bash
# Train Random Forest classifier
python src/ml/random_forest.py

# Train XGBoost classifier
python src/ml/xgboost_model.py

# Train LSTM network
python src/ml/lstm_model.py

# Generate ensemble predictions
python src/ml/ensemble.py

# Run SHAP explainability analysis
python src/ml/explainability.py
```

### 4. RL Agent Training

```bash
# Train PPO agent
python src/rl/ppo_agent.py

# Train DQN agent
python src/rl/dqn_agent.py
```

### 5. Backtesting & Walk-Forward Optimization

```bash
# Run walk-forward optimization with rolling train/test windows
python src/backtesting/walk_forward.py
```

### 6. Risk Analytics

```bash
# Run Monte Carlo VaR simulation and stress tests
python src/risk/monte_carlo.py

# Calculate VaR metrics
python src/risk/var_calculator.py
```

### 7. Dashboards

```bash
# Launch the Streamlit dashboard
streamlit run visualizations/dashboard.py
```

For the R Shiny dashboard:
```R
# From the r_code/shiny_app directory
shiny::runApp("r_code/shiny_app")
```

---

## R Replication

The `r_code/` directory contains full R replications of core Python modules:

| R Script | Replicates |
|----------|-----------|
| `signal_generation.R` | Technical indicator calculation and composite signal voting |
| `ml_models.R` | Random Forest and XGBoost model training with `caret` |
| `monte_carlo.R` | Correlated GBM simulation, VaR, CVaR, and stress testing |
| `shiny_app/app.R` | Interactive dashboard with equity curves, risk metrics, and trade logs |

---

## Power BI Dashboard

The Power BI implementation includes:

- **Star Schema Data Model**: 4 dimension tables (`dim_currency_pair`, `dim_date`, `dim_strategy`, `dim_time`) and 3 fact tables (`fact_market_data`, `fact_signals`, `fact_trades`)
- **7 DAX Measure Files**: Core signals, performance, risk, time intelligence, pair analysis, strategy measures, and advanced analytics

Import the CSV files from `powerbi/data_model/` into Power BI Desktop and apply the DAX measures from `powerbi/dax_measures/`.

---

## Excel Validation

The `excel/validation_workbook.xlsx` contains data validation checks and summary computations for cross-referencing with the Python and R outputs.

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test modules
pytest tests/test_signals.py -v
pytest tests/test_backtester.py -v
pytest tests/test_risk.py -v
```

---

## Documentation

| Document | Path |
|----------|------|
| **Full Project Report** | `docs/report/forex_signal_report.md` |
| **Executive Presentation** | `docs/presentation/final_presentation.md` |
| **Case Study: JPY Carry Trade Unwind** | `docs/case_studies/case1_jpn_carry_unwind.md` |
| **Case Study: EUR/USD Parity** | `docs/case_studies/case2_eur_usd_divergence.md` |
| **Case Study: USD/INR RBI Intervention** | `docs/case_studies/case3_usd_inr_rbi.md` |
| **Case Study: EUR/CHF Floor Abandonment** | `docs/case_studies/case4_eur_chf_floor.md` |

---

## Currency Pairs

| # | Pair | Category | Pip Size |
|---|------|----------|----------|
| 1 | EUR/USD | Major (Free-floating) | 0.0001 |
| 2 | USD/JPY | Major (Safe-haven) | 0.01 |
| 3 | GBP/USD | Major (Free-floating) | 0.0001 |
| 4 | AUD/USD | Commodity Currency | 0.0001 |
| 5 | USD/INR | Emerging Market (Managed float) | 0.01 |

---

## Technologies Used

| Category | Technologies |
|----------|-------------|
| **Languages** | Python 3.10+, R 4.0+ |
| **ML/DL** | scikit-learn, XGBoost, TensorFlow/Keras, SHAP |
| **Reinforcement Learning** | Stable-Baselines3, Gymnasium |
| **Data Processing** | pandas, NumPy, SciPy |
| **Visualization** | Plotly, Matplotlib, Seaborn, Streamlit |
| **R Packages** | tidyverse, TTR, caret, randomForest, xgboost, shiny, plotly |
| **BI Tools** | Power BI (DAX), Excel (openpyxl) |
| **Data Source** | Yahoo Finance (yfinance) |
| **Testing** | pytest |

---

## License

This project is developed as an academic assessment submission.
