from setuptools import setup, find_packages

setup(
    name="forex_signal_lab",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "tensorflow>=2.14.0",
        "stable-baselines3>=2.1.0",
        "gymnasium>=0.28.1",
        "shap>=0.43.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0",
        "streamlit>=1.25.0",
        "yfinance>=0.2.0",
        "openpyxl>=3.1.0",
        "ta>=0.10.0",
    ],
    author="Data Analyst",
    description="Forex Trading Signal AI Agent Platform",
)
