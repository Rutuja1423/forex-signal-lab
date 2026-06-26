import os
import pickle
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from src.ml.utils import get_ml_features, prepare_data

class XGBModelTrainer:
    """
    Trains and validates an XGBoost Classifier on Forex data.
    """
    def __init__(self, model_path="src/ml/xgboost_model.pkl"):
        self.model_path = model_path
        self.feature_cols = get_ml_features()
        # multiclass: 3 classes (0=HOLD, 1=BUY, 2=SELL)
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="mlogloss",
            n_jobs=-1
        )

    def train_with_cv(self, X_train, y_train):
        """
        Runs TimeSeriesSplit cross-validation (5 folds) on training data.
        """
        print("Running 5-Fold TimeSeriesSplit Cross-Validation for XGBoost...")
        tscv = TimeSeriesSplit(n_splits=5)
        fold_accs = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
            
            fold_model = XGBClassifier(
                n_estimators=100, # use 100 for faster CV
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="mlogloss",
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
        Trains final XGBoost model using early stopping on validation set,
        evaluates on test set, and saves the model.
        """
        print("\nTraining final XGBoost model with early stopping...")
        
        # Fit model
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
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
        importances.to_csv("src/ml/xgb_feature_importances.csv")
        print("Feature importances saved to src/ml/xgb_feature_importances.csv")

if __name__ == "__main__":
    feature_cols = get_ml_features()
    
    # Load data
    print("Preparing data splits...")
    X_train, y_train, _ = prepare_data("data/processed/features_train_data.csv", feature_cols)
    X_val, y_val, _ = prepare_data("data/processed/features_val_data.csv", feature_cols)
    X_test, y_test, _ = prepare_data("data/processed/features_test_data.csv", feature_cols)
    
    trainer = XGBModelTrainer()
    trainer.train_with_cv(X_train, y_train)
    trainer.train_final(X_train, y_train, X_val, y_val, X_test, y_test)
