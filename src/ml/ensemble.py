import os
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from src.ml.utils import get_ml_features

class ForexMLEnsemble:
    """
    Ensemble classifier that combines predictions from:
    - Random Forest
    - XGBoost
    - LSTM
    Uses soft voting (averaging probabilities) to generate final signals and confidence.
    """
    def __init__(self, 
                 rf_path="src/ml/random_forest_model.pkl",
                 xgb_path="src/ml/xgboost_model.pkl",
                 lstm_path="src/ml/lstm_model.keras",
                 scaler_path="src/ml/lstm_scaler.pkl"):
        
        self.feature_cols = get_ml_features()
        
        # Load RF
        print(f"Loading RF model from {rf_path}...")
        with open(rf_path, "rb") as f:
            self.rf_model = pickle.load(f)
            
        # Load XGBoost
        print(f"Loading XGBoost model from {xgb_path}...")
        with open(xgb_path, "rb") as f:
            self.xgb_model = pickle.load(f)
            
        # Load LSTM and scaler
        print(f"Loading LSTM model from {lstm_path}...")
        self.lstm_model = tf.keras.models.load_model(lstm_path)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    def predict_probabilities(self, df):
        """
        Generates probability predictions for all 3 models.
        Returns:
            probs (np.ndarray): (N, 3) array of averaged class probabilities.
        """
        # Ensure correct ordering and data cleaning
        df_clean = df.sort_values(["PairID", "DateTime"]).reset_index(drop=True)
        X = df_clean[self.feature_cols]
        
        # RF and XGBoost probabilities
        prob_rf = self.rf_model.predict_proba(X)
        prob_xgb = self.xgb_model.predict_proba(X)
        
        # LSTM probabilities (requires scaling and sequences)
        prob_lstm = np.zeros_like(prob_rf)
        # Default first 20 candles of each pair to neutral probability [1/3, 1/3, 1/3]
        prob_lstm[:] = [1.0/3, 1.0/3, 1.0/3]
        
        # Scale features for LSTM
        X_scaled = self.scaler.transform(X)
        
        # Build sequences per pair
        sequence_length = 20
        for pair_id, group in df_clean.groupby("PairID"):
            indices = group.index
            group_scaled = X_scaled[indices]
            
            # Prepare sequences for tf prediction
            seq_inputs = []
            valid_indices = []
            for i in range(sequence_length, len(group)):
                seq_inputs.append(group_scaled[i-sequence_length:i])
                valid_indices.append(indices[i])
                
            if seq_inputs:
                seq_inputs = np.array(seq_inputs)
                lstm_preds = self.lstm_model.predict(seq_inputs, verbose=0)
                prob_lstm[valid_indices] = lstm_preds
                
        # soft voting (averaging probabilities)
        # shape: (N, 3)
        prob_ensemble = (prob_rf + prob_xgb + prob_lstm) / 3.0
        return prob_ensemble, df_clean

    def generate_ensemble_signals(self, df):
        """
        Runs the ensemble, identifies the best class, maps to labels, and scores confidence.
        """
        probs, df_clean = self.predict_probabilities(df)
        
        # Best class: 0=HOLD, 1=BUY, 2=SELL
        pred_classes = np.argmax(probs, axis=1)
        confidence = np.max(probs, axis=1)
        
        # Map classes to text labels
        class_map = {0: "HOLD", 1: "BUY", 2: "SELL"}
        signal_labels = [class_map[c] for c in pred_classes]
        
        # Map classes to numeric trade signal direction (0 for HOLD, 1 for BUY/LONG, -1 for SELL/SHORT)
        num_map = {0: 0, 1: 1, 2: -1}
        signal_numeric = [num_map[c] for c in pred_classes]
        
        results = pd.DataFrame({
            "DateTime": df_clean["DateTime"],
            "PairName": df_clean["PairName"],
            "PairID": df_clean["PairID"],
            "Prob_HOLD": probs[:, 0],
            "Prob_BUY": probs[:, 1],
            "Prob_SELL": probs[:, 2],
            "SignalType": signal_labels,
            "Signal_Numeric": signal_numeric,
            "Confidence": confidence
        }, index=df_clean.index)
        
        return results

if __name__ == "__main__":
    # Test on test set
    import os
    test_path = "data/processed/features_test_data.csv"
    if os.path.exists(test_path):
        ensemble = ForexMLEnsemble()
        test_df = pd.read_csv(test_path)
        test_df["DateTime"] = pd.to_datetime(test_df["DateTime"])
        
        sig_df = ensemble.generate_ensemble_signals(test_df)
        print("\nEnsemble signals generated on Test set:")
        print(sig_df["SignalType"].value_counts())
        print(f"Average confidence score: {sig_df['Confidence'].mean():.4f}")
        
        output_path = "data/processed/ensemble_signals_test.csv"
        sig_df.to_csv(output_path, index=False)
        print(f"Saved ensemble signals to {output_path}")
