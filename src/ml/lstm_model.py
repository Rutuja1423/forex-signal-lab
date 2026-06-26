import os
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from src.ml.utils import get_ml_features, prepare_data

def create_pair_sequences(X, y, df, feature_cols, sequence_length=20):
    """
    Creates sequential inputs (sequence_length, n_features) per currency pair
    to avoid data leakage across different pairs.
    """
    X_seq = []
    y_seq = []
    
    df_temp = df.copy()
    df_temp["Target"] = y
    
    # Standardize features first
    scaler = StandardScaler()
    df_temp[feature_cols] = scaler.fit_transform(df_temp[feature_cols])
    
    for pair_id, group in df_temp.groupby("PairID"):
        group = group.sort_values("DateTime").reset_index(drop=True)
        group_X = group[feature_cols].values
        group_y = group["Target"].values
        
        for i in range(sequence_length, len(group)):
            X_seq.append(group_X[i-sequence_length:i])
            y_seq.append(group_y[i])
            
    return np.array(X_seq), np.array(y_seq), scaler

class LSTMModelTrainer:
    """
    Trains and evaluates an LSTM neural network on sequential Forex data.
    """
    def __init__(self, sequence_length=20, n_features=38, model_path="src/ml/lstm_model.keras"):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model_path = model_path
        
        self.model = Sequential([
            LSTM(128, input_shape=(sequence_length, n_features), return_sequences=True),
            Dropout(0.3),
            LSTM(64, return_sequences=False),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dense(3, activation="softmax") # 3 classes: 0=HOLD, 1=BUY, 2=SELL
        ])
        
        self.model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

    def train_final(self, X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, y_test_seq):
        """
        Trains the LSTM model with early stopping and saves it.
        """
        print("\nTraining LSTM Model...")
        
        # One-hot encode targets
        y_train_cat = to_categorical(y_train_seq, num_classes=3)
        y_val_cat = to_categorical(y_val_seq, num_classes=3)
        
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
        
        self.model.fit(
            X_train_seq, y_train_cat,
            validation_data=(X_val_seq, y_val_cat),
            epochs=20, # keeping it fast but effective
            batch_size=64,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Evaluate on Validation Set
        val_probs = self.model.predict(X_val_seq)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = accuracy_score(y_val_seq, val_preds)
        print(f"\n--- Validation Set Performance (Acc: {val_acc:.4f}) ---")
        print(classification_report(y_val_seq, val_preds, target_names=["HOLD", "BUY", "SELL"]))
        
        # Evaluate on Test Set
        test_probs = self.model.predict(X_test_seq)
        test_preds = np.argmax(test_probs, axis=1)
        test_acc = accuracy_score(y_test_seq, test_preds)
        print(f"\n--- Test Set Performance (Acc: {test_acc:.4f}) ---")
        print(classification_report(y_test_seq, test_preds, target_names=["HOLD", "BUY", "SELL"]))
        
        # Save model
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")

if __name__ == "__main__":
    feature_cols = get_ml_features()
    
    # Load raw data
    print("Preparing data splits...")
    X_train, y_train, df_tr = prepare_data("data/processed/features_train_data.csv", feature_cols)
    X_val, y_val, df_va = prepare_data("data/processed/features_val_data.csv", feature_cols)
    X_test, y_test, df_te = prepare_data("data/processed/features_test_data.csv", feature_cols)
    
    # Create sequences
    print("Creating sequence data...")
    X_train_seq, y_train_seq, scaler = create_pair_sequences(X_train, y_train, df_tr, feature_cols)
    X_val_seq, y_val_seq, _ = create_pair_sequences(X_val, y_val, df_va, feature_cols)
    X_test_seq, y_test_seq, _ = create_pair_sequences(X_test, y_test, df_te, feature_cols)
    
    # Save the scaler as well so we can standardize data in real-time or backtesting
    with open("src/ml/lstm_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
        
    print(f"Train seq shape: {X_train_seq.shape}, target: {y_train_seq.shape}")
    print(f"Val seq shape: {X_val_seq.shape}, target: {y_val_seq.shape}")
    print(f"Test seq shape: {X_test_seq.shape}, target: {y_test_seq.shape}")
    
    trainer = LSTMModelTrainer(n_features=len(feature_cols))
    trainer.train_final(X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, y_test_seq)
