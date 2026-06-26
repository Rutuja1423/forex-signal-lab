# monte_carlo.R
# Replicates Monte Carlo VaR engine and stress testing in R

library(tidyverse)

# Parameters matching Python engine
pairs <- c("EUR/USD", "USD/JPY", "GBP/USD", "AUD/USD", "USD/INR")
corr_matrix <- matrix(c(
   1.00, -0.15,  0.85,  0.65, -0.20,
  -0.15,  1.00, -0.20, -0.10,  0.35,
   0.85, -0.20,  1.00,  0.55, -0.15,
   0.65, -0.10,  0.55,  1.00, -0.10,
  -0.20,  0.35, -0.15, -0.10,  1.00
), nrow = 5, byrow = TRUE)

spot_prices <- c(1.08, 155.0, 1.25, 0.66, 83.5)
vols <- c(0.08, 0.12, 0.09, 0.10, 0.04)
drifts <- c(0.01, -0.02, 0.015, 0.005, 0.02)
positions <- c(100000, 100000, 100000, 100000, 100000) # Lot notional USD amounts

n_sims <- 5000
horizon <- 10 # 10-day horizon
dt <- 1.0 / 252.0

# 1. GBM Simulation function
simulate_paths <- function(spots, v, d, corr_mat) {
  n_pairs <- length(spots)
  # Cholesky decomposition for correlated variables
  # Add regularization for positive definite
  corr_mat_reg <- corr_mat + diag(1e-8, n_pairs)
  L <- t(chol(corr_mat_reg)) # t() since R chol() returns upper triangular
  
  # Initialize paths (n_sims x horizon x n_pairs)
  paths <- array(0, dim = c(n_sims, horizon, n_pairs))
  
  for (i in 1:n_pairs) {
    paths[, 1, i] <- spots[i]
  }
  
  for (t in 2:horizon) {
    Z <- matrix(rnorm(n_sims * n_pairs), nrow = n_sims, ncol = n_pairs)
    # Correlate standard normals
    corr_Z <- Z %*% t(L)
    
    for (i in 1:n_pairs) {
      paths[, t, i] <- paths[, t-1, i] * exp(
        (d[i] - 0.5 * v[i]^2) * dt + 
        v[i] * sqrt(dt) * corr_Z[, i]
      )
    }
  }
  return(paths)
}

# 2. Portfolio P&L calculation
compute_portfolio_var <- function(paths, notional, conf = 0.95) {
  n_pairs <- dim(paths)[3]
  
  # Calculate returns at the horizon
  returns <- (paths[, horizon, ] - paths[, 1, ]) / paths[, 1, ]
  
  # Portfolio P&L = returns * notional (assuming long positions)
  pnl_per_pair <- returns * matrix(rep(notional, each = n_sims), nrow = n_sims)
  pnl <- rowSums(pnl_per_pair)
  
  # Value at Risk (VaR)
  var_val <- quantile(pnl, 1 - conf)
  
  # Conditional Value at Risk (CVaR)
  cvar_val <- mean(pnl[pnl <= var_val])
  
  return(list(var = var_val, cvar = cvar_val, pnl = pnl))
}

# 3. Stress Test function
run_stress_test_r <- function(spots, v, d, notional, scenario) {
  adj_spots <- spots
  adj_vols <- v
  adj_drifts <- d
  
  if (scenario == "boj_shock") {
    # USD/JPY drops 10%, volatility spikes
    idx <- which(pairs == "USD/JPY")
    adj_spots[idx] <- adj_spots[idx] * 0.90
    adj_vols[idx] <- adj_vols[idx] * 2.0
  } else if (scenario == "global_risk_off") {
    # USD strengthens, JPY strengthens, others weaken, vols increase
    eur_idx <- which(pairs == "EUR/USD")
    gbp_idx <- which(pairs == "GBP/USD")
    aud_idx <- which(pairs == "AUD/USD")
    jpy_idx <- which(pairs == "USD/JPY")
    
    adj_spots[c(eur_idx, gbp_idx, aud_idx)] <- adj_spots[c(eur_idx, gbp_idx, aud_idx)] * 0.95
    adj_spots[jpy_idx] <- adj_spots[jpy_idx] * 0.92
    adj_vols <- adj_vols * 1.5
  } else if (scenario == "em_crisis") {
    # USD/INR spikes, volatility spikes
    inr_idx <- which(pairs == "USD/INR")
    adj_spots[inr_idx] <- adj_spots[inr_idx] * 1.08
    adj_vols[inr_idx] <- adj_vols[inr_idx] * 2.5
  }
  
  paths <- simulate_paths(adj_spots, adj_vols, adj_drifts, corr_matrix)
  results <- compute_portfolio_var(paths, notional)
  return(results)
}

# Run Baseline
print("Running Monte Carlo baseline in R...")
paths <- simulate_paths(spot_prices, vols, drifts, corr_matrix)
baseline <- compute_portfolio_var(paths, positions)

print("--- Baseline Monte Carlo Results in R ---")
print(paste("10-Day VaR (95%): $", round(baseline$var, 2)))
print(paste("10-Day CVaR (95%): $", round(baseline$cvar, 2)))
print(paste("Average Sim P&L: $", round(mean(baseline$pnl), 2)))

# Run Stressed
print("\nRunning Stressed Scenarios in R...")
scenarios <- c("boj_shock", "global_risk_off", "em_crisis")
stress_results <- list()

for (sc in scenarios) {
  res <- run_stress_test_r(spot_prices, vols, drifts, positions, sc)
  print(paste(" ", toupper(sc), "-> Stressed VaR: $", round(res$var, 2), ", Stressed CVaR: $", round(res$cvar, 2)))
  stress_results[[sc]] <- res
}

# Save R Monte Carlo outputs
dir.create("r_code/output", showWarnings = FALSE)
write_csv(data.frame(PnL = baseline$pnl), "r_code/output/mc_pnl_dist_r.csv")

# Save summary text file
sink("r_code/output/monte_carlo_results_r.txt")
cat("=== R MONTE CARLO SIMULATION RESULTS ===\n\n")
cat("Baseline 10-Day VaR (95%): $", round(baseline$var, 2), "\n")
cat("Baseline 10-Day CVaR (95%): $", round(baseline$cvar, 2), "\n")
cat("Baseline Mean Sim P&L: $", round(mean(baseline$pnl), 2), "\n\n")
cat("--- Stressed Scenarios ---\n")
for (sc in scenarios) {
  cat(toupper(sc), "-> VaR: $", round(stress_results[[sc]]$var, 2), ", CVaR: $", round(stress_results[[sc]]$cvar, 2), "\n")
}
sink()
print("\nSaved R Monte Carlo results to r_code/output/")
