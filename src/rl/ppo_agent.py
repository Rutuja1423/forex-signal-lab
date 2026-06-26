import os
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from src.rl.forex_env import ForexTradingEnv

def train_ppo(
    train_path="data/processed/features_train_data.csv",
    test_path="data/processed/features_test_data.csv",
    model_path="src/rl/ppo_forex_agent",
    timesteps=50000
):
    print("Loading data for RL PPO training...")
    df_train = pd.read_csv(train_path)
    df_train["DateTime"] = pd.to_datetime(df_train["DateTime"])
    
    df_test = pd.read_csv(test_path)
    df_test["DateTime"] = pd.to_datetime(df_test["DateTime"])
    
    # We train the agent on EUR/USD first as a baseline (or all pairs by concatenating)
    # Let's train on EUR/USD (PairID: 1) to ensure stable convergence
    df_train_eur = df_train[df_train["PairID"] == 1].reset_index(drop=True)
    df_test_eur = df_test[df_test["PairID"] == 1].reset_index(drop=True)
    
    print(f"Training env: {df_train_eur.shape[0]} rows. Test env: {df_test_eur.shape[0]} rows.")
    
    # Instantiate environments
    # We use reward_type="drawdown" for training to enforce risk-aversion,
    # and reward_type="pnl" for evaluation to check absolute profit
    env_train = ForexTradingEnv(df_train_eur, reward_type="drawdown")
    env_test = ForexTradingEnv(df_test_eur, reward_type="pnl")
    
    print("\nInitializing PPO agent...")
    model = PPO(
        "MlpPolicy",
        env_train,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        clip_range=0.2,
        ent_coef=0.01, # encourage some exploration
        verbose=1,
        seed=42
    )
    
    print(f"Training PPO for {timesteps} timesteps...")
    model.learn(total_timesteps=timesteps)
    
    # Save PPO agent
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"PPO agent saved to {model_path}.zip")
    
    # Evaluate on Test Set
    print("\nEvaluating trained PPO agent on out-of-sample Test set...")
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
    
    results_path = "data/processed/ppo_eval_results_eur.csv"
    results.to_csv(results_path, index=False)
    print(f"Saved evaluation results to {results_path}")
    
    # Print metrics
    final_equity = equities[-1]
    total_return = (final_equity - env_test.start_capital) / env_test.start_capital * 100
    print(f"Initial Capital: ${env_test.start_capital:,.2f}")
    print(f"Final Equity: ${final_equity:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Max Drawdown: {env_test.drawdown * 100:.2f}%")
    
    # Calculate win rate
    # PnL increments
    pnl_diffs = np.diff([0] + pnl_history)
    wins = pnl_diffs[pnl_diffs > 0]
    losses = pnl_diffs[pnl_diffs < 0]
    win_rate = len(wins) / (len(wins) + len(losses)) * 100 if (len(wins) + len(losses)) > 0 else 0.0
    print(f"Step-level Win Rate: {win_rate:.2f}%")

if __name__ == "__main__":
    train_ppo()
