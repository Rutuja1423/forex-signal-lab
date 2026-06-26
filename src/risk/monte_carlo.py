import os
import pandas as pd
import numpy as np

class FXMonteCarloEngine:
    """
    Simulates multi-pair correlated exchange rate paths using Geometric Brownian Motion (GBM).
    Used for portfolio VaR calculation and stress testing (parallel shifts, vol shocks, corr breakdowns).
    """
    def __init__(self, pairs, corr_matrix, n_sims=1000, horizon=252):
        self.pairs = pairs
        self.corr = corr_matrix
        self.n_sims = n_sims
        self.horizon = horizon

    def generate_paths(self, spot_prices, vols, drifts):
        """
        Generates correlated GBM price paths.
        Args:
            spot_prices (list/np.ndarray): Starting spot prices of each currency pair.
            vols (list/np.ndarray): Annualized volatility of each currency pair.
            drifts (list/np.ndarray): Annualized drift rate of each currency pair.
        Returns:
            paths (np.ndarray): Shape (n_sims, horizon, n_pairs) representing the price paths.
        """
        n = len(self.pairs)
        # Cholesky decomposition for correlated random variables
        # Add small value to diagonal for numerical stability (ensure positive definite)
        corr_matrix_reg = self.corr + np.eye(n) * 1e-8
        L = np.linalg.cholesky(corr_matrix_reg)
        
        dt = 1.0 / 252.0
        paths = np.zeros((self.n_sims, self.horizon, n))
        
        for i in range(n):
            paths[:, 0, i] = spot_prices[i]
            
        for t in range(1, self.horizon):
            Z = np.random.standard_normal((self.n_sims, n))
            corr_Z = Z @ L.T
            
            for i in range(n):
                # GBM equation
                paths[:, t, i] = paths[:, t-1, i] * np.exp(
                    (drifts[i] - 0.5 * vols[i]**2) * dt + 
                    vols[i] * np.sqrt(dt) * corr_Z[:, i]
                )
                
        return paths

    def compute_portfolio_var(self, paths, notional_usd, conf=0.95):
        """
        Computes VaR and CVaR for a portfolio based on simulated price paths.
        Args:
            paths (np.ndarray): Simulated paths, shape (n_sims, horizon, n_pairs)
            notional_usd (list/np.ndarray): Notional exposure per pair in USD.
        Returns:
            var (float): Value at Risk in USD.
            cvar (float): Conditional Value at Risk in USD.
            pnl (np.ndarray): P&L distribution at the horizon.
        """
        notional_usd = np.array(notional_usd)
        # Compute returns for each simulation at the horizon
        returns = (paths[:, -1, :] - paths[:, 0, :]) / paths[:, 0, :]
        
        # P&L per pair = notional * return  (simplification: all positions long)
        pnl_per_pair = returns * notional_usd
        pnl = np.sum(pnl_per_pair, axis=1)
        
        # Value at Risk
        var = np.percentile(pnl, (1.0 - conf) * 100)
        
        # CVaR (Expected Shortfall)
        cvar = np.mean(pnl[pnl <= var])
        
        return var, cvar, pnl

    def run_stress_test(self, spot_prices, vols, drifts, positions, scenario="normal"):
        """
        Runs stress tests under different central bank divergence and volatility regimes.
        """
        n = len(self.pairs)
        adjusted_spots = np.array(spot_prices).copy()
        adjusted_vols = np.array(vols).copy()
        adjusted_drifts = np.array(drifts).copy()
        
        # Adjust parameters based on scenario
        if scenario == "boj_shock":
            # USD/JPY drops 10%, volatility spikes
            for i, p in enumerate(self.pairs):
                if p == "USD/JPY":
                    adjusted_spots[i] *= 0.90
                    adjusted_vols[i] *= 2.0
        elif scenario == "global_risk_off":
            # USD strengthens, JPY strengthens, others weaken, vols increase
            for i, p in enumerate(self.pairs):
                if p in ["EUR/USD", "GBP/USD", "AUD/USD"]:
                    adjusted_spots[i] *= 0.95 # USD strengthens against quote currencies
                elif p == "USD/JPY":
                    adjusted_spots[i] *= 0.92 # JPY strengthens
                adjusted_vols[i] *= 1.5
        elif scenario == "em_crisis":
            # USD/INR spikes, volatility spikes
            for i, p in enumerate(self.pairs):
                if p == "USD/INR":
                    adjusted_spots[i] *= 1.08 # INR crashes 8%
                    adjusted_vols[i] *= 2.5
                    
        paths = self.generate_paths(adjusted_spots, adjusted_vols, adjusted_drifts)
        var, cvar, pnl = self.compute_portfolio_var(paths, positions)
        return var, cvar, pnl

if __name__ == "__main__":
    pairs = ["EUR/USD", "USD/JPY", "GBP/USD", "AUD/USD", "USD/INR"]
    
    # 5x5 Correlation matrix
    corr = np.array([
        [1.00, -0.15, 0.85, 0.65, -0.20],
        [-0.15, 1.00, -0.20, -0.10, 0.35],
        [0.85, -0.20, 1.00, 0.55, -0.15],
        [0.65, -0.10, 0.55, 1.00, -0.10],
        [-0.20, 0.35, -0.15, -0.10, 1.00]
    ])
    
    engine = FXMonteCarloEngine(pairs, corr, n_sims=5000, horizon=10) # 10-day horizon
    
    spot_prices = [1.08, 155.0, 1.25, 0.66, 83.5]
    vols = [0.08, 0.12, 0.09, 0.10, 0.04]
    drifts = [0.01, -0.02, 0.015, 0.005, 0.02]
    
    # Positions in lots (1 lot of each)
    # Positions mapped to USD value of quotes.
    # EUR/USD, GBP/USD, AUD/USD quote is USD. USD/JPY, USD/INR quote is JPY/INR.
    # We simplify by defining standard unit positions:
    positions = [100000, 100000, 100000, 100000, 100000]
    
    print("Running Monte Carlo simulations...")
    paths = engine.generate_paths(spot_prices, vols, drifts)
    var, cvar, pnl = engine.compute_portfolio_var(paths, positions)
    
    print("\n--- Baseline Monte Carlo Results ---")
    print(f"10-Day VaR (95%): ${var:,.2f}")
    print(f"10-Day CVaR (95%): ${cvar:,.2f}")
    print(f"Average Sim PnL: ${np.mean(pnl):,.2f}")
    
    # Run Stress Tests
    print("\nRunning Stressed Scenarios...")
    for scenario in ["boj_shock", "global_risk_off", "em_crisis"]:
        sv, sc, sp = engine.run_stress_test(spot_prices, vols, drifts, positions, scenario)
        print(f"  {scenario.upper()} -> 10-Day Stressed VaR: ${sv:,.2f}, Stressed CVaR: ${sc:,.2f}")
        
    # Save a sample of Baseline simulation results
    os.makedirs("visualizations", exist_ok=True)
    pd.DataFrame({"PnL": pnl}).to_csv("visualizations/monte_carlo_pnl_dist.csv", index=False)
    print("\nSaved simulation distribution to visualizations/monte_carlo_pnl_dist.csv")
