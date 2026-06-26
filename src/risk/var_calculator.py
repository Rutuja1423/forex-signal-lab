import numpy as np
import pandas as pd

class ForexVarCalculator:
    """
    Calculates Value at Risk (VaR) and Conditional Value at Risk (CVaR)
    using Parametric, Historical, and Monte Carlo methods.
    """
    def __init__(self, confidence=0.95):
        self.confidence = confidence

    def calculate_parametric_var(self, returns, horizon=1):
        """
        Parametric (Variance-Covariance) VaR = Mean - Z * Std.
        Returns:
            var (float): Value at Risk as a return percentage (negative number or absolute positive).
            cvar (float): Conditional Value at Risk (Expected Shortfall) under normal distribution.
        """
        if len(returns) < 5:
            return 0.0, 0.0
        
        mean = np.mean(returns)
        std = np.std(returns)
        
        # Z-scores: 95% -> 1.645, 99% -> 2.33
        if self.confidence == 0.95:
            z_score = 1.645
        elif self.confidence == 0.99:
            z_score = 2.33
        else:
            from scipy.stats import norm
            z_score = norm.ppf(self.confidence)
            
        # Z-score times volatility scaled by sqrt of horizon
        var = (mean - z_score * std) * np.sqrt(horizon)
        
        # CVaR for a normal distribution: Mean - std * (pdf(Z) / (1 - alpha))
        from scipy.stats import norm
        alpha = 1.0 - self.confidence
        cvar = (mean - std * (norm.pdf(z_score) / alpha)) * np.sqrt(horizon)
        
        return var, cvar

    def calculate_historical_var(self, returns, horizon=1):
        """
        Historical Simulation VaR based on percentile of sorted returns.
        """
        if len(returns) < 5:
            return 0.0, 0.0
            
        scaled_returns = returns * np.sqrt(horizon)
        percentile = (1.0 - self.confidence) * 100
        
        var = np.percentile(scaled_returns, percentile)
        
        # CVaR is the average return of all observations worse than VaR
        losses = scaled_returns[scaled_returns <= var]
        cvar = np.mean(losses) if len(losses) > 0 else var
        
        return var, cvar

    def calculate_monte_carlo_var_from_scenarios(self, mc_scenarios_path="data/mc_scenarios.csv"):
        """
        Calculates VaR and CVaR from pre-computed Monte Carlo scenarios in CSV.
        Expects a column 'PortfolioPnL' in the CSV file.
        """
        try:
            df = pd.read_csv(mc_scenarios_path)
            pnl = df["PortfolioPnL"].values
            
            percentile = (1.0 - self.confidence) * 100
            var = np.percentile(pnl, percentile)
            
            losses = pnl[pnl <= var]
            cvar = np.mean(losses) if len(losses) > 0 else var
            
            return var, cvar, pnl
        except Exception as e:
            print(f"Error loading Monte Carlo scenarios: {e}")
            return 0.0, 0.0, None

if __name__ == "__main__":
    # Test calculations
    calc = ForexVarCalculator(confidence=0.95)
    
    # Generate test returns
    np.random.seed(42)
    test_returns = np.random.normal(0.0001, 0.005, 1000)
    
    p_var, p_cvar = calc.calculate_parametric_var(test_returns)
    h_var, h_cvar = calc.calculate_historical_var(test_returns)
    mc_var, mc_cvar, _ = calc.calculate_monte_carlo_var_from_scenarios("data/mc_scenarios.csv")
    
    print("Test Return VaR Summary:")
    print(f"  Parametric VaR (95%): {p_var * 100:.4f}%, CVaR: {p_cvar * 100:.4f}%")
    print(f"  Historical VaR (95%): {h_var * 100:.4f}%, CVaR: {h_cvar * 100:.4f}%")
    print(f"  Monte Carlo PnL VaR (95%): ${mc_var:,.2f}, CVaR: ${mc_cvar:,.2f}")
