import os
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from src.ml.utils import get_ml_features, prepare_data

class RFModelTrainer:
    """
    Trains and validates a RandomForestClassifier on Forex data.
    Uses TimeSeriesSplit cross-validation to prevent look-ahead bias.
    """
    def __init__(self, model_path="src/ml/random_forest_model.pkl"):
        self.model_path = model_path
        self.feature_cols = get_ml_features()
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1
        )

    def train_with_cv(self, X_train, y_train):
        """
        Runs TimeSeriesSplit cross-validation (5 folds) on training data.
        """
        print("Running 5-Fold TimeSeriesSplit Cross-Validation...")
        tscv = TimeSeriesSplit(n_splits=5)
        fold_accs = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
            
            fold_model = RandomForestClassifier(
                n_estimators=100, # use 100 for faster CV
                max_depth=8,
                min_samples_leaf=20,
                random_state=42,
                n_jobs=-1
            )
            fold_model.fit(X_tr, y_tr)
            preds = fold_model.predict(X_va)
            acc = accuracy_score(y_va, preds)
            fold_accs.append(acc)
            print(f"  Fold {fold+1} Accuracy: {acc:.4f}")
            
        print(f"Mean CV Accuracy: {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
        return fold_accs

    def train_final(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """
        Trains the final model on full train data, evaluates on val and test sets, and saves it.
        """
        print("\nTraining final Random Forest model on complete training set...")
        self.model.fit(X_train, y_train)
        
        # Evaluate on Validation Set
        val_preds = self.model.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        print(f"\n--- Validation Set Performance (Acc: {val_acc:.4f}) ---")
        print(classification_report(y_val, val_preds, target_names=["HOLD", "BUY", "SELL"]))
        
        # Evaluate on Test Set
        test_preds = self.model.predict(X_test)
        test_acc = accuracy_score(y_test, test_preds)
        print(f"\n--- Test Set Performance (Acc: {test_acc:.4f}) ---")
        print(classification_report(y_test, test_preds, target_names=["HOLD", "BUY", "SELL"]))
        
        # Save model
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {self.model_path}")
        
        # Save feature importances
        importances = pd.Series(self.model.feature_importances_, index=self.feature_cols)
        importances = importances.sort_values(ascending=False)
        importances.to_csv("src/ml/rf_feature_importances.csv")
        print("Feature importances saved to src/ml/rf_feature_importances.csv")

if __name__ == "__main__":
    feature_cols = get_ml_features()
    
    # Load data
    print("Preparing data splits...")
    X_train, y_train, _ = prepare_data("data/processed/features_train_data.csv", feature_cols)
    X_val, y_val, _ = prepare_data("data/processed/features_val_data.csv", feature_cols)
    X_test, y_test, _ = prepare_data("data/processed/features_test_data.csv", feature_cols)
    
    print(f"Data shapes: Train X={X_train.shape}, y={y_train.shape}")
    print(f"Data shapes: Val X={X_val.shape}, y={y_val.shape}")
    print(f"Data shapes: Test X={X_test.shape}, y={y_test.shape}")
    
    trainer = RFModelTrainer()
    trainer.train_with_cv(X_train, y_train)
    trainer.train_final(X_train, y_train, X_val, y_val, X_test, y_test)
