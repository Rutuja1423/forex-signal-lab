import os
import pandas as pd
import numpy as np
import yfinance as yf

class ForexDataFetcher:
    """
    Downloads historical hourly Forex data from Yahoo Finance for 5 currency pairs:
    EUR/USD, USD/JPY, GBP/USD, AUD/USD, USD/INR.
    """
    TICKERS = {
        1: ("EUR/USD", "EURUSD=X", 1.2, 0.0001),     # PairID: (Name, Ticker, BaseSpread, PipSize)
        2: ("USD/JPY", "USDJPY=X", 1.4, 0.01),
        3: ("GBP/USD", "GBPUSD=X", 1.5, 0.0001),
        4: ("AUD/USD", "AUDUSD=X", 1.6, 0.0001),
        5: ("USD/INR", "USDINR=X", 2.5, 0.01)
    }

    def __init__(self, output_dir="data/fetched"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def fetch_pair(self, pair_id, period="2y"):
        """
        Fetches hourly data for a single currency pair and generates realistic spreads.
        """
        pair_name, ticker, base_spread, pip_size = self.TICKERS[pair_id]
        print(f"Fetching {pair_name} ({ticker}) for period={period}...")
        
        try:
            # Download hourly data
            df = yf.download(ticker, period=period, interval="1h")
            if df.empty:
                print(f"Warning: No data fetched for {pair_name}")
                return None
            
            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # Reset index to make Datetime a column
            df = df.reset_index()
            
            # Standardize column names
            df = df.rename(columns={
                df.columns[0]: "DateTime",
                "Open": "Open",
                "High": "High",
                "Low": "Low",
                "Close": "Close",
                "Volume": "Volume"
            })
            
            # yfinance index is DatetimeIndex. Let's convert to string UTC format
            df["DateTime"] = pd.to_datetime(df["DateTime"]).dt.tz_convert("UTC")
            
            # Add metadata
            df["PairID"] = pair_id
            df["PairName"] = pair_name
            
            # Clean and fill volumes if zero (common in forex yfinance data)
            # Forex volume is often 0 on yfinance. If so, let's generate realistic volume
            # based on typical hour-of-day trading activity.
            df = self._simulate_volumes_and_spreads(df, pair_id, base_spread)
            
            # Keep only required columns
            df = df[["DateTime", "PairID", "PairName", "Open", "High", "Low", "Close", "Volume", "Spread"]]
            
            # Sort by DateTime
            df = df.sort_values("DateTime").reset_index(drop=True)
            
            # Save to file
            safe_name = pair_name.replace("/", "_").lower()
            output_path = os.path.join(self.output_dir, f"{safe_name}_hourly.csv")
            df.to_csv(output_path, index=False)
            print(f"Saved {len(df)} rows to {output_path}")
            
            return df
            
        except Exception as e:
            print(f"Error fetching {pair_name}: {e}")
            return None

    def fetch_all(self, period="2y"):
        """
        Fetches hourly data for all 5 currency pairs.
        """
        all_data = []
        for pair_id in self.TICKERS.keys():
            df = self.fetch_pair(pair_id, period=period)
            if df is not None:
                all_data.append(df)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            combined_path = os.path.join(self.output_dir, "combined_forex_price_data.csv")
            combined_df.to_csv(combined_path, index=False)
            print(f"Saved combined data ({len(combined_df)} rows) to {combined_path}")
            return combined_df
        return None

    def _simulate_volumes_and_spreads(self, df, pair_id, base_spread):
        """
        Forex volume in yfinance is frequently zero. We simulate tick volume and spreads
        based on the UTC hour of day to reflect session liquidity (London/NY overlap vs Tokyo vs Sydney).
        """
        hours = df["DateTime"].dt.hour
        
        # Volatility/Liquidity multiplier based on session hour
        # London: 7-16 UTC, NY: 13-21 UTC, Tokyo: 0-9 UTC, Sydney: 22-6 UTC
        # Overlap (London-NY): 13-16 UTC (Highest volume, lowest spreads)
        # Quiet Asian/Pacific: 22-0 UTC (Lowest volume, highest spreads)
        
        multipliers = []
        for hr in hours:
            if 13 <= hr <= 16: # London-NY Overlap
                mult = 0.8
            elif 7 <= hr <= 12 or 17 <= hr <= 21: # Active Europe / US
                mult = 1.0
            elif 0 <= hr <= 6: # Active Asia
                mult = 1.3
            else: # Quiet hours (Tokyo late / Sydney morning gap)
                mult = 1.6
            multipliers.append(mult)
            
        multipliers = np.array(multipliers)
        
        # Simulate spreads
        # spread = base_spread * multiplier + noise
        np.random.seed(42 + pair_id) # ensure reproducible but distinct noise
        noise = np.random.normal(0, 0.1, size=len(df))
        spreads = np.clip(base_spread * multipliers + noise, 0.5, 10.0)
        df["Spread"] = np.round(spreads, 2)
        
        # Simulate volumes
        # base average volume
        base_volumes = {1: 3000, 2: 2500, 3: 2800, 4: 2000, 5: 1500}
        base_vol = base_volumes.get(pair_id, 2000)
        
        # volume is inversely proportional to spread multiplier
        # high spread -> low volume; low spread -> high volume
        volume_mult = 1.5 / multipliers
        vol_noise = np.random.lognormal(mean=0, sigma=0.3, size=len(df))
        df["Volume"] = (base_vol * volume_mult * vol_noise).astype(int)
        
        return df

if __name__ == "__main__":
    fetcher = ForexDataFetcher()
    fetcher.fetch_all(period="2y")
