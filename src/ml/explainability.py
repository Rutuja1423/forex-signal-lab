import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg") # Non-interactive backend
import matplotlib.pyplot as plt
import shap
from src.ml.utils import get_ml_features, prepare_data

def run_shap_analysis(
    model_path="src/ml/xgboost_model.pkl",
    data_path="data/processed/features_test_data.csv",
    output_dir="visualizations"
):
    os.makedirs(output_dir, exist_ok=True)
    feature_cols = get_ml_features()
    
    # Load model
    print(f"Loading model from {model_path} for SHAP analysis...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    # Load data
    print(f"Loading test data from {data_path}...")
    X, y, df = prepare_data(data_path, feature_cols)
    
    # Sample a subset of data for fast SHAP computation
    # SHAP can be slow on very large datasets
    sample_size = 500
    if len(X) > sample_size:
        np.random.seed(42)
        idx = np.random.choice(X.index, size=sample_size, replace=False)
        X_sample = X.loc[idx]
        y_sample = y.loc[idx]
    else:
        X_sample = X
        y_sample = y
        
    print(f"Computing SHAP values for {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # For multiclass (HOLD, BUY, SELL), shap_values is a list of arrays:
    # class 0 (HOLD), class 1 (BUY), class 2 (SELL)
    print("Generating SHAP summary plots...")
    classes = ["HOLD", "BUY", "SELL"]
    
    for i, class_name in enumerate(classes):
        plt.figure(figsize=(10, 6))
        
        # In newer SHAP versions, shap_values might be a list or a 3D numpy array
        if isinstance(shap_values, list):
            vals = shap_values[i]
        else:
            vals = shap_values[:, :, i] if len(shap_values.shape) == 3 else shap_values
            
        shap.summary_plot(vals, X_sample, show=False)
        plt.title(f"SHAP Feature Importance Summary - {class_name} Signals")
        plt.tight_layout()
        
        out_path = os.path.join(output_dir, f"shap_summary_{class_name.lower()}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"  Saved SHAP plot to {out_path}")
        
    print("SHAP explainability analysis completed successfully!")

if __name__ == "__main__":
    run_shap_analysis()
