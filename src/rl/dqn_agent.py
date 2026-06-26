import os
import pandas as pd
import numpy as np
from stable_baselines3 import DQN
from src.rl.forex_env import ForexTradingEnv

def train_dqn(
    train_path="data/processed/features_train_data.csv",
    test_path="data/processed/features_test_data.csv",
    model_path="src/rl/dqn_forex_agent",
    timesteps=50000
):
    print("Loading data for RL DQN training...")
    df_train = pd.read_csv(train_path)
    df_train["DateTime"] = pd.to_datetime(df_train["DateTime"])
    
    df_test = pd.read_csv(test_path)
    df_test["DateTime"] = pd.to_datetime(df_test["DateTime"])
    
    # Train on EUR/USD (PairID: 1)
    df_train_eur = df_train[df_train["PairID"] == 1].reset_index(drop=True)
    df_test_eur = df_test[df_test["PairID"] == 1].reset_index(drop=True)
    
    print(f"Training env: {df_train_eur.shape[0]} rows. Test env: {df_test_eur.shape[0]} rows.")
    
    # Instantiate environments
    env_train = ForexTradingEnv(df_train_eur, reward_type="drawdown")
    env_test = ForexTradingEnv(df_test_eur, reward_type="pnl")
    
    print("\nInitializing DQN agent...")
    model = DQN(
        "MlpPolicy",
        env_train,
        learning_rate=1e-4,
        buffer_size=50000,
        exploration_fraction=0.2,
        exploration_final_eps=0.01,
        gamma=0.99,
        verbose=1,
        seed=42
    )
    
    print(f"Training DQN for {timesteps} timesteps...")
    model.learn(total_timesteps=timesteps)
    
    # Save DQN agent
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"DQN agent saved to {model_path}.zip")
    
    # Evaluate on Test Set
    print("\nEvaluating trained DQN agent on out-of-sample Test set...")
    obs, info = env_test.reset()
    done = False
    
    actions = []
    equities = [env_test.start_capital]
    pnl_history = []
    positions = []
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env_test.step(action)
        
        actions.append(action)
        equities.append(info["equity"])
        pnl_history.append(info["realized_pnl"] + info["unrealized_pnl"])
        positions.append(info["position"])
        
    results = pd.DataFrame({
        "DateTime": df_test_eur.iloc[1:]["DateTime"].reset_index(drop=True),
        "Close": df_test_eur.iloc[1:]["Close"].reset_index(drop=True),
        "Action": actions,
        "Position": positions,
        "Equity": equities[1:],
        "PnL": pnl_history
    })
    
    results_path = "data/processed/dqn_eval_results_eur.csv"
    results.to_csv(results_path, index=False)
    print(f"Saved evaluation results to {results_path}")
    
    # Print metrics
    final_equity = equities[-1]
    total_return = (final_equity - env_test.start_capital) / env_test.start_capital * 100
    print(f"Initial Capital: ${env_test.start_capital:,.2f}")
    print(f"Final Equity: ${final_equity:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Max Drawdown: {env_test.drawdown * 100:.2f}%")
    
    pnl_diffs = np.diff([0] + pnl_history)
    wins = pnl_diffs[pnl_diffs > 0]
    losses = pnl_diffs[pnl_diffs < 0]
    win_rate = len(wins) / (len(wins) + len(losses)) * 100 if (len(wins) + len(losses)) > 0 else 0.0
    print(f"Step-level Win Rate: {win_rate:.2f}%")

if __name__ == "__main__":
    train_dqn()
