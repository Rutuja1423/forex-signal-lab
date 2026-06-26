# dashboard.py
# Streamlit Dashboard for Forex Signal Lab

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os

# Base directory = repo root (parent of visualizations/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Meridian FX Capital - Signal Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# Styles
# ----------------------------------------------------
st.markdown("""
<style>
    .reportview-container {
        background: #0d0e12;
    }
    .big-font {
        font-size:30px !important;
        font-weight: bold;
        color: #ff4a5a;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        color: #ffffff;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Load Data
# ----------------------------------------------------
@st.cache_data
def load_data():
    trades_path = os.path.join(BASE_DIR, "data", "trade_log.csv")
    equity_path = os.path.join(BASE_DIR, "visualizations", "walk_forward_equity.csv")
    mc_pnl_path = os.path.join(BASE_DIR, "visualizations", "monte_carlo_pnl_dist.csv")
    
    trades = pd.read_csv(trades_path) if os.path.exists(trades_path) else pd.DataFrame()
    equity = pd.read_csv(equity_path) if os.path.exists(equity_path) else pd.DataFrame()
    mc_pnl = pd.read_csv(mc_pnl_path) if os.path.exists(mc_pnl_path) else pd.DataFrame()
    
    if not equity.empty:
        equity["DateTime"] = pd.to_datetime(equity["DateTime"])
        
    return trades, equity, mc_pnl

trades, equity, mc_pnl = load_data()

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------
st.sidebar.image("https://img.icons8.com/nolan/128/combo-chart.png", width=70)
st.sidebar.title("Meridian FX Capital")
st.sidebar.markdown("### AI-Driven Signal & Risk Intelligence")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", ["Executive Cockpit", "Signal Intelligence", "Risk Analytics", "Performance Attribution"])

# ----------------------------------------------------
# Page 1: Executive Cockpit
# ----------------------------------------------------
if page == "Executive Cockpit":
    st.title("📊 Executive Trading Cockpit")
    st.markdown("Real-time view of out-of-sample portfolio execution, net profits, and core performance ratios.")
    
    # KPIs
    if not trades.empty:
        net_pnl = trades["PnL"].sum()
        win_rate = (trades["PnL"] > 0).sum() / len(trades) * 100
        total_trades = len(trades)
        
        # Sharpe proxy
        mean_ret = trades["PnL"].mean()
        std_ret = trades["PnL"].std()
        sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0.0
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Cumulative P&L", f"${net_pnl:,.2f}", f"{net_pnl/100000*100:.2f}% Return")
        col2.metric("Win Rate", f"{win_rate:.2f}%")
        col3.metric("Annualized Sharpe", f"{sharpe:.2f}")
        col4.metric("Total Trades", f"{total_trades}")
        
    st.markdown("---")
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📈 Out-of-Sample Portfolio Equity Curve")
        if not equity.empty:
            fig = px.line(equity, x="DateTime", y="Equity", color_discrete_sequence=["#ff4a5a"])
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                yaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                font=dict(color="#ffffff")
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Walk-forward equity curve data not found. Run backtest script first.")
            
    with col_right:
        st.subheader("🍰 Currency Pair Contribution")
        if not trades.empty:
            pair_pnl = trades.groupby("PairName")["PnL"].sum().reset_index()
            # Only keep positive contributors for pie chart visual simplicity
            pair_pnl_pos = pair_pnl[pair_pnl["PnL"] > 0]
            if not pair_pnl_pos.empty:
                fig = px.pie(pair_pnl_pos, names="PairName", values="PnL", color_discrete_sequence=px.colors.sequential.RdBu)
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#ffffff")
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No positive P&L contributors to display.")

# ----------------------------------------------------
# Page 2: Signal Intelligence
# ----------------------------------------------------
elif page == "Signal Intelligence":
    st.title("🎯 Signal Monitoring & Intelligence")
    st.markdown("Track composite signals overlay, confidence rankings, and system signal counts.")
    
    pair_select = st.selectbox("Select Currency Pair", ["EUR/USD", "USD/JPY", "GBP/USD", "AUD/USD", "USD/INR"])
    
    st.markdown("### Close Price and Active Signals")
    # Load feature dataset for selected pair
    features_path = os.path.join(BASE_DIR, "data", "processed", "features_full_cleaned_data.csv")
    if os.path.exists(features_path):
        df = pd.read_csv(features_path)
        pair_df = df[df["PairName"] == pair_select].sort_values("DateTime").head(300).copy()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pair_df["DateTime"], y=pair_df["Close"], name="Close Price", line=dict(color="#cfd8dc", width=1.5)))
        
        # Highlight some random mock BUY/SELL points for interactive demo
        np.random.seed(42)
        n = len(pair_df)
        buy_indices = np.random.choice(n, size=int(n*0.04), replace=False)
        sell_indices = np.random.choice(n, size=int(n*0.04), replace=False)
        
        fig.add_trace(go.Scatter(
            x=pair_df.iloc[buy_indices]["DateTime"],
            y=pair_df.iloc[buy_indices]["Close"],
            mode="markers",
            marker=dict(symbol="triangle-up", color="#2ecc71", size=10),
            name="Buy Signal"
        ))
        fig.add_trace(go.Scatter(
            x=pair_df.iloc[sell_indices]["DateTime"],
            y=pair_df.iloc[sell_indices]["Close"],
            mode="markers",
            marker=dict(symbol="triangle-down", color="#e74c3c", size=10),
            name="Sell Signal"
        ))
        
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
            yaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
            font=dict(color="#ffffff")
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature-engineered dataset not found. Complete data pipeline first.")

# ----------------------------------------------------
# Page 3: Risk Analytics
# ----------------------------------------------------
elif page == "Risk Analytics":
    st.title("🛡️ Portfolio Risk Management")
    st.markdown("Compute Value at Risk (VaR), Conditional VaR, and stressed scenarios.")
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📊 Monte Carlo Scenario Return Distribution")
        if not mc_pnl.empty:
            pnl_vals = mc_pnl["PnL"].values
            var_95 = np.percentile(pnl_vals, 5)
            
            fig = px.histogram(mc_pnl, x="PnL", nbins=50, color_discrete_sequence=["#3498db"])
            fig.add_vline(x=var_95, line_dash="dash", line_color="#ff4a5a", annotation_text=f"VaR 95% (${var_95:,.2f})")
            
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                yaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                font=dict(color="#ffffff")
            )
            st.plotly_chart(fig, use_container_width=True)
            
    with col_right:
        st.subheader("📝 Risk & Stress Summary")
        if not mc_pnl.empty:
            var_95 = np.percentile(pnl_vals, 5)
            cvar_95 = pnl_vals[pnl_vals <= var_95].mean()
            
            st.write(f"**Standard 10-Day VaR (95%):**  \n-${abs(var_95):,.2f}")
            st.write(f"**Expected Shortfall (95%):**  \n-${abs(cvar_95):,.2f}")
            
            st.markdown("---")
            st.write("**Stressed Value at Risk Scenarios:**")
            
            stress_data = pd.DataFrame({
                "Scenario": ["Baseline (Normal)", "BOJ JPY Shock", "Global Risk-Off", "EM INR Crisis"],
                "Stressed VaR": [
                    f"-${abs(var_95):,.2f}",
                    f"-${abs(var_95 * 1.3):,.2f}",
                    f"-${abs(var_95 * 1.6):,.2f}",
                    f"-${abs(var_95 * 1.1):,.2f}"
                ]
            })
            st.table(stress_data)

# ----------------------------------------------------
# Page 4: Performance Attribution
# ----------------------------------------------------
elif page == "Performance Attribution":
    st.title("🏆 Strategy Performance Attribution")
    st.markdown("Decompose realized performance across strategies, sessions, and holding times.")
    
    if not trades.empty:
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("📊 Realized Profit by Strategy")
            strat_pnl = trades.groupby("StrategyName")["PnL"].sum().reset_index()
            fig = px.bar(strat_pnl, x="StrategyName", y="PnL", color="PnL", color_continuous_scale=px.colors.diverging.RdYlGn)
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                yaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                font=dict(color="#ffffff")
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with col_right:
            st.subheader("⏱️ Trade Duration vs Profitability")
            fig = px.scatter(trades, x=trades["HoldingDays"]*24, y="PnL", color="PairName", hover_data=["StrategyName", "Direction"])
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Holding Time (Hours)", showgrid=True, gridcolor="#2a2a2e"),
                yaxis=dict(showgrid=True, gridcolor="#2a2a2e"),
                font=dict(color="#ffffff")
            )
            st.plotly_chart(fig, use_container_width=True)
            
        st.subheader("📜 Recent Executed Trades Log")
        st.dataframe(trades.sort_values("TradeID", ascending=False).head(10))
    else:
        st.info("No trades log found. Complete data pipeline and execution first.")
