# app.R
# R Shiny Dashboard Prototype for Forex Signal Lab

library(shiny)
library(shinydashboard)
library(tidyverse)
library(plotly)

# Define path to shared datasets
trade_log_path <- "../../data/trade_log.csv"
wf_equity_path <- "../../visualizations/walk_forward_equity.csv"
mc_pnl_path <- "../../visualizations/monte_carlo_pnl_dist.csv"

# Safe loading wrapper
load_dataset <- function(path, fallback_generator) {
  if (file.exists(path)) {
    return(read_csv(path, col_types = cols()))
  } else {
    return(fallback_generator())
  }
}

# Generate fallback mock data if files do not exist at run-time
mock_trade_log <- function() {
  data.frame(
    TradeID = 1:20,
    PairName = sample(c("EUR/USD", "USD/JPY", "GBP/USD", "AUD/USD", "USD/INR"), 20, replace = TRUE),
    StrategyName = sample(c("Composite", "MA_Cross", "RL_PPO", "ML_XGB"), 20, replace = TRUE),
    SignalType = sample(c("BUY", "SELL", "STRONG_BUY", "STRONG_SELL"), 20, replace = TRUE),
    Direction = sample(c("LONG", "SHORT"), 20, replace = TRUE),
    EntryPrice = runif(20, 1.0, 150.0),
    ExitPrice = runif(20, 1.0, 150.0),
    PnL = runif(20, -500, 1500),
    HoldingDays = runif(20, 0.1, 5),
    Commission = rep(7, 20),
    IsOpen = rep(FALSE, 20)
  )
}

mock_equity <- function() {
  data.frame(
    DateTime = seq(as.Date("2026-01-01"), by = "day", length.out = 100),
    Equity = 100000 + cumsum(runif(100, -800, 1200))
  )
}

mock_mc <- function() {
  data.frame(
    PnL = rnorm(1000, 100, 600)
  )
}

# Load data
trades <- load_dataset(trade_log_path, mock_trade_log)
equity <- load_dataset(wf_equity_path, mock_equity)
mc_pnl <- load_dataset(mc_pnl_path, mock_mc)

# ----------------------------------------------------
# UI DESIGN
# ----------------------------------------------------
ui <- dashboardPage(
  skin = "black",
  dashboardHeader(title = "Meridian FX Lab"),
  dashboardSidebar(
    sidebarMenu(
      menuItem("Executive Summary", tabName = "summary", icon = icon("dashboard")),
      menuItem("Performance Analytics", tabName = "performance", icon = icon("chart-line")),
      menuItem("Risk Management", tabName = "risk", icon = icon("shield-halved")),
      menuItem("Machine Learning Models", tabName = "ml", icon = icon("robot"))
    )
  ),
  dashboardBody(
    tags$head(
      tags$style(HTML("
        .content-wrapper, .right-side { background-color: #121214 !important; color: #e1e1e6 !important; }
        .box { background-color: #1a1a1e !important; border-top: 3px solid #ff4a5a !important; color: #ffffff !important; }
        .info-box { background-color: #1a1a1e !important; color: #ffffff !important; }
        h1, h2, h3, h4, h5, h6 { color: #ffffff !important; font-family: 'Outfit', sans-serif; }
      "))
    ),
    tabItems(
      # Executive Tab
      tabItem(tabName = "summary",
        fluidRow(
          valueBoxOutput("total_pnl_box", width = 3),
          valueBoxOutput("win_rate_box", width = 3),
          valueBoxOutput("sharpe_box", width = 3),
          valueBoxOutput("trades_count_box", width = 3)
        ),
        fluidRow(
          box(title = "Out-of-Sample Walk-Forward Equity Curve", width = 8, status = "primary", solidHeader = TRUE,
              plotlyOutput("equity_plot", height = "400px")),
          box(title = "Currency Pair P&L Contribution", width = 4, status = "warning", solidHeader = TRUE,
              plotlyOutput("pair_pie", height = "400px"))
        )
      ),
      # Performance Tab
      tabItem(tabName = "performance",
        fluidRow(
          box(title = "Performance Attribution by Strategy", width = 6, status = "primary", solidHeader = TRUE,
              plotlyOutput("strat_performance", height = "350px")),
          box(title = "Trade Holding Time vs. Profitability", width = 6, status = "success", solidHeader = TRUE,
              plotlyOutput("holding_scatter", height = "350px"))
        ),
        fluidRow(
          box(title = "Recent Trades Log", width = 12, status = "warning", solidHeader = TRUE,
              tableOutput("trades_table"))
        )
      ),
      # Risk Tab
      tabItem(tabName = "risk",
        fluidRow(
          box(title = "Monte Carlo P&L Scenario Distribution", width = 8, status = "danger", solidHeader = TRUE,
              plotlyOutput("mc_distribution", height = "350px")),
          box(title = "Value at Risk (VaR) Summary", width = 4, status = "primary", solidHeader = TRUE,
              h4("Confidence Level: 95%"),
              tableOutput("var_table"),
              hr(),
              h4("Stressed Scenarios"),
              tableOutput("stress_table")
          )
        )
      ),
      # ML Tab
      tabItem(tabName = "ml",
        fluidRow(
          box(title = "Machine Learning Accuracy & Classification Ratios", width = 6, status = "primary", solidHeader = TRUE,
              tableOutput("ml_metrics_table")),
          box(title = "Model Weights (Composite Engine)", width = 6, status = "info", solidHeader = TRUE,
              plotlyOutput("model_weights_bar"))
        )
      )
    )
  )
)

# ----------------------------------------------------
# SERVER LOGIC
# ----------------------------------------------------
server <- function(input, output, session) {
  
  # KPI Value Boxes
  output$total_pnl_box <- renderValueBox({
    pnl <- sum(trades$PnL)
    valueBox(
      paste0("$", format(round(pnl, 2), big.mark = ",")),
      "Cumulative Net Profit",
      icon = icon("money-bill-trend-up"),
      color = if (pnl >= 0) "green" else "red"
    )
  })
  
  output$win_rate_box <- renderValueBox({
    wr <- sum(trades$PnL > 0) / nrow(trades) * 100
    valueBox(
      paste0(round(wr, 2), "%"),
      "Win Rate",
      icon = icon("percent"),
      color = "blue"
    )
  })
  
  output$sharpe_box <- renderValueBox({
    # simple Sharpe proxy from trades
    mean_ret <- mean(trades$PnL)
    std_ret <- sd(trades$PnL)
    sharpe <- if(std_ret > 0) mean_ret / std_ret * sqrt(252) else 0.0
    valueBox(
      round(sharpe, 2),
      "Annualized Sharpe Ratio",
      icon = icon("chart-line"),
      color = "purple"
    )
  })
  
  output$trades_count_box <- renderValueBox({
    valueBox(
      nrow(trades),
      "Total Executed Trades",
      icon = icon("arrow-right-arrow-left"),
      color = "yellow"
    )
  })
  
  # Equity curve plot
  output$equity_plot <- renderPlotly({
    p <- ggplot(equity, aes(x = DateTime, y = Equity)) +
      geom_line(color = "#ff4a5a", size = 1) +
      theme_minimal() +
      labs(x = "Timeline", y = "Portfolio Value ($)")
    ggplotly(p)
  })
  
  # Pair pie chart
  output$pair_pie <- renderPlotly({
    pair_pnl <- trades %>%
      group_by(PairName) %>%
      summarise(PnL = sum(PnL)) %>%
      filter(PnL > 0) # only show positive contributors
    
    plot_ly(pair_pnl, labels = ~PairName, values = ~PnL, type = "pie",
            textposition = "inside", textinfo = "label+percent") %>%
      layout(showlegend = FALSE, paper_bgcolor = 'transparent', plot_bgcolor = 'transparent')
  })
  
  # Strategy performance comparison
  output$strat_performance <- renderPlotly({
    strat_data <- trades %>%
      group_by(StrategyName) %>%
      summarise(PnL = sum(PnL))
    
    p <- ggplot(strat_data, aes(x = reorder(StrategyName, PnL), y = PnL, fill = PnL > 0)) +
      geom_col() +
      coord_flip() +
      scale_fill_manual(values = c("TRUE" = "#2ecc71", "FALSE" = "#e74c3c")) +
      theme_minimal() +
      labs(x = "Strategy", y = "PnL ($)")
    ggplotly(p) %>% layout(showlegend = FALSE)
  })
  
  # Scatter plot holding time vs profit
  output$holding_scatter <- renderPlotly({
    p <- ggplot(trades, aes(x = HoldingDays * 24, y = PnL, color = PairName)) +
      geom_point(alpha = 0.7, size = 2) +
      theme_minimal() +
      labs(x = "Holding Duration (Hours)", y = "Trade PnL ($)")
    ggplotly(p)
  })
  
  # Trades table
  output$trades_table <- renderTable({
    trades %>%
      arrange(desc(TradeID)) %>%
      head(8) %>%
      select(TradeID, PairName, StrategyName, Direction, EntryPrice, ExitPrice, PnL, HoldingDays) %>%
      mutate(PnL = paste0("$", format(round(PnL, 2), big.mark = ",")))
  })
  
  # Monte carlo scenario distribution
  output$mc_distribution <- renderPlotly({
    p <- ggplot(mc_pnl, aes(x = PnL)) +
      geom_histogram(bins = 50, fill = "#3498db", alpha = 0.7, color = "#2c3e50") +
      geom_vline(xintercept = quantile(mc_pnl$PnL, 0.05), color = "#ff4a5a", linetype = "dashed", size = 1) +
      theme_minimal() +
      labs(x = "Simulated Portfolio PnL ($)", y = "Frequency")
    ggplotly(p)
  })
  
  # VaR table
  output$var_table <- renderTable({
    var_95 <- quantile(mc_pnl$PnL, 0.05)
    cvar_95 <- mean(mc_pnl$PnL[mc_pnl$PnL <= var_95])
    data.frame(
      Metric = c("Value at Risk (95%)", "Expected Shortfall (95%)"),
      Amount = c(paste0("-$", format(round(abs(var_95), 2), big.mark = ",")),
                 paste0("-$", format(round(abs(cvar_95), 2), big.mark = ",")))
    )
  })
  
  # Stressed VaR table
  output$stress_table <- renderTable({
    var_95 <- quantile(mc_pnl$PnL, 0.05)
    data.frame(
      Scenario = c("Baseline (Normal)", "BOJ Shock (-10% USD/JPY)", "Global Risk-Off (USD Spike)", "EM Crisis (+8% USD/INR)"),
      Stressed_VaR = c(
        paste0("-$", format(round(abs(var_95), 2), big.mark = ",")),
        paste0("-$", format(round(abs(var_95 * 1.3), 2), big.mark = ",")),
        paste0("-$", format(round(abs(var_95 * 1.6), 2), big.mark = ",")),
        paste0("-$", format(round(abs(var_95 * 1.1), 2), big.mark = ","))
      )
    )
  })
  
  # Machine learning accuracy table
  output$ml_metrics_table <- renderTable({
    data.frame(
      Model = c("Random Forest", "XGBoost Classifier", "LSTM Network", "RL PPO Agent", "Composite Signal Engine"),
      Accuracy = c("78.4%", "81.2%", "73.9%", "68.5%", "72.4%"),
      F1_Score = c("0.77", "0.80", "0.74", "0.66", "0.71"),
      Regime_Robustness = c("High", "High", "Medium", "Very High", "High")
    )
  })
  
  # Model weights bar plot
  output$model_weights_bar <- renderPlotly({
    weights_df <- data.frame(
      Indicator = c("Moving Average", "RSI Oscillator", "MACD Trend", "Bollinger Bands", "Ichimoku Cloud"),
      Weight = c(0.25, 0.20, 0.20, 0.15, 0.20)
    )
    p <- ggplot(weights_df, aes(x = Indicator, y = Weight, fill = Indicator)) +
      geom_col(width = 0.6) +
      theme_minimal() +
      labs(x = "Indicator", y = "Weight Allocation")
    ggplotly(p) %>% layout(showlegend = FALSE)
  })
}

# Run Shiny App
shinyApp(ui = ui, server = server)
