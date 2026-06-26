import os
import pandas as pd
import numpy as np

class ForexPreprocessor:
    """
    Cleans and preprocesses the fetched Forex price data.
    Provides chronological train/validation/test splits.
    """
    def __init__(self, data_path="data/fetched/combined_forex_price_data.csv", output_dir="data/processed"):
        self.data_path = data_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def load_and_clean(self):
        """
        Loads the combined price data, performs cleaning, and standardizes timezone.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Combined data file not found at {self.data_path}. Run fetcher first.")
        
        print(f"Loading data from {self.data_path}...")
        df = pd.read_csv(self.data_path)
        
        # Ensure DateTime is parsed as UTC datetime objects
        df["DateTime"] = pd.to_datetime(df["DateTime"], utc=True)
        
        # Check for missing values
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            print(f"Warning: Found {missing_count} missing values. Filling using forward-fill...")
            df = df.sort_values(["PairID", "DateTime"]).ffill().bfill()
            
        # Standardize formatting
        df["Open"] = df["Open"].astype(float)
        df["High"] = df["High"].astype(float)
        df["Low"] = df["Low"].astype(float)
        df["Close"] = df["Close"].astype(float)
        df["Volume"] = df["Volume"].astype(int)
        df["Spread"] = df["Spread"].astype(float)
        
        print(f"Data cleaned. Total rows: {len(df)}")
        return df

    def split_data(self, df, train_ratio=0.6, val_ratio=0.2):
        """
        Splits the dataset chronologically per pair into train, validation, and test sets.
        """
        train_data = []
        val_data = []
        test_data = []
        
        # Sort by DateTime to ensure chronological order
        df = df.sort_values(["PairID", "DateTime"]).reset_index(drop=True)
        
        for pair_id, group in df.groupby("PairID"):
            n = len(group)
            train_idx = int(n * train_ratio)
            val_idx = int(n * (train_ratio + val_ratio))
            
            pair_train = group.iloc[:train_idx]
            pair_val = group.iloc[train_idx:val_idx]
            pair_test = group.iloc[val_idx:]
            
            train_data.append(pair_train)
            val_data.append(pair_val)
            test_data.append(pair_test)
            
            print(f"Pair {group['PairName'].iloc[0]} split: "
                  f"Train={len(pair_train)}, Val={len(pair_val)}, Test={len(pair_test)}")
            
        train_df = pd.concat(train_data, ignore_index=True)
        val_df = pd.concat(val_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True)
        
        return train_df, val_df, test_df

    def process_and_save(self):
        """
        Executes the ingestion, cleaning, splitting, and saving pipeline.
        """
        df = self.load_and_clean()
        train_df, val_df, test_df = self.split_data(df)
        
        # Save split datasets
        train_path = os.path.join(self.output_dir, "train_data.csv")
        val_path = os.path.join(self.output_dir, "val_data.csv")
        test_path = os.path.join(self.output_dir, "test_data.csv")
        full_path = os.path.join(self.output_dir, "full_cleaned_data.csv")
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        df.to_csv(full_path, index=False)
        
        print(f"Splits saved to {self.output_dir}/")
        return train_df, val_df, test_df

if __name__ == "__main__":
    preprocessor = ForexPreprocessor()
    preprocessor.process_and_save()
