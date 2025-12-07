#!/usr/bin/env python3
"""
This script creates all necessary files for the QSVM project.
Run this to automatically generate all required files.
"""
import os

# Create src directory if it doesn't exist
os.makedirs('src', exist_ok=True)

print("Creating all project files...")
print("=" * 70)

# File contents dictionary
files = {}

# ============================================================================
# src/__init__.py
# ============================================================================
files['src/__init__.py'] = '''"""
Quantum-Enhanced SVM for Financial Prediction
Source package initialization
"""

__version__ = '1.0.0'
__author__ = 'Prajwal S S Reddy, Samyama Gunjal G H, Ramya R S, Nayana G Bhat'

# Make imports available at package level
from .qsvm import HybridQSVM
from .data_loader import DataLoader
from .evaluation import evaluate_with_cv, print_results

__all__ = ['HybridQSVM', 'DataLoader', 'evaluate_with_cv', 'print_results']
'''

# ============================================================================
# src/data_loader.py
# ============================================================================
files['src/data_loader.py'] = '''"""
Data loader for financial market prediction.
Fetches S&P 500 stocks, cryptocurrencies, forex pairs, and FRED economic indicators.
Matches conference paper requirements.
"""
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """
    Loads and prepares financial data matching conference paper:
    - S&P 500 stocks (10 representative stocks)
    - Cryptocurrencies (BTC, ETH)
    - Forex pairs (EUR/USD, GBP/USD)
    - FRED economic indicators (via Yahoo Finance equivalents)
    """
    
    def __init__(self, start_date='2020-01-01', end_date='2023-01-01', n_components=8):
        """
        Initialize data loader.
        
        Args:
            start_date: Start date for data fetching
            end_date: End date for data fetching
            n_components: Number of PCA components (default 8, matching paper)
        """
        self.start_date = start_date
        self.end_date = end_date
        self.n_components = n_components
        
        # S&P 500 stocks (10 representative stocks)
        self.stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ']
        
        # Cryptocurrencies
        self.cryptos = ['BTC-USD', 'ETH-USD']
        
        # Forex pairs
        self.forex = ['EURUSD=X', 'GBPUSD=X']
        
        # FRED economic indicators (Yahoo Finance equivalents)
        self.fred_indicators = {
            '^TNX': 'DGS10',  # 10-Year Treasury Rate
            '^IRX': 'FEDFUNDS',  # Federal Funds Rate
            'CL=F': 'DCOILWTICO',  # Crude Oil Price
            'GC=F': 'GOLD'  # Gold Futures Price
        }
        
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        
    def _calculate_technical_indicators(self, df):
        """Calculate 24 technical indicators for a given dataframe."""
        indicators = df.copy()
        
        # Volume features
        if 'Volume' in df.columns:
            indicators['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        else:
            indicators['OBV'] = 0
        
        # Trend indicators
        for period in [5, 10, 20]:
            indicators[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
            indicators[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
        
        # MACD
        ema12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema26 = df['Close'].ewm(span=26, adjust=False).mean()
        indicators['MACD'] = ema12 - ema26
        indicators['MACD_signal'] = indicators['MACD'].ewm(span=9, adjust=False).mean()
        indicators['MACD_hist'] = indicators['MACD'] - indicators['MACD_signal']
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        indicators['RSI'] = 100 - (100 / (1 + rs))
        
        # Rate of Change (ROC)
        indicators['ROC'] = df['Close'].pct_change(periods=10) * 100
        
        # Momentum
        indicators['Momentum'] = df['Close'].diff(10)
        
        # Stochastic Oscillator
        low_14 = df['Low'].rolling(window=14).min()
        high_14 = df['High'].rolling(window=14).max()
        indicators['Stochastic'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
        
        # ATR (Average True Range)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        indicators['ATR'] = true_range.rolling(window=14).mean()
        
        # Bollinger Bands
        sma20 = df['Close'].rolling(window=20).mean()
        std20 = df['Close'].rolling(window=20).std()
        indicators['BB_upper'] = sma20 + (std20 * 2)
        indicators['BB_lower'] = sma20 - (std20 * 2)
        indicators['BB_width'] = indicators['BB_upper'] - indicators['BB_lower']
        
        # Volatility
        indicators['Volatility'] = df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252)
        
        # Williams %R
        indicators['Williams_R'] = -100 * ((high_14 - df['Close']) / (high_14 - low_14))
        
        # Fill NaN values
        indicators = indicators.bfill().ffill().fillna(0)
        
        return indicators
    
    def _fetch_ticker_data(self, ticker, ticker_type='stock'):
        """Fetch data for a single ticker."""
        try:
            data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
            
            if data.empty:
                return None
            
            # Handle multi-index columns
            if isinstance(data.columns, pd.MultiIndex):
                data = data.droplevel(level=1, axis=1)
            
            # Ensure required columns
            required_cols = ['Open', 'High', 'Low', 'Close']
            if not all(col in data.columns for col in required_cols):
                return None
            
            data['Ticker'] = ticker
            data['TickerType'] = ticker_type
            
            return data[['Open', 'High', 'Low', 'Close', 'Volume', 'Ticker', 'TickerType']]
            
        except Exception as e:
            print(f"Warning: Could not fetch {ticker}: {e}")
            return None
    
    def fetch_data(self):
        """Fetch all financial data from multiple sources."""
        print("Fetching S&P 500 stocks...")
        stock_data = [self._fetch_ticker_data(t, 'stock') for t in self.stocks]
        stock_data = [d for d in stock_data if d is not None]
        
        print("Fetching cryptocurrencies...")
        crypto_data = [self._fetch_ticker_data(t, 'crypto') for t in self.cryptos]
        crypto_data = [d for d in crypto_data if d is not None]
        
        print("Fetching forex pairs...")
        forex_data = [self._fetch_ticker_data(t, 'forex') for t in self.forex]
        forex_data = [d for d in forex_data if d is not None]
        
        print("Fetching FRED economic indicators...")
        fred_data = [self._fetch_ticker_data(t, 'indicator') for t, _ in self.fred_indicators.items()]
        fred_data = [d for d in fred_data if d is not None]
        
        # Combine all data
        all_data = stock_data + crypto_data + forex_data + fred_data
        
        if not all_data:
            raise ValueError("No data could be fetched. Check internet connection.")
        
        combined_df = pd.concat(all_data, axis=0, ignore_index=False)
        combined_df = combined_df.sort_index()
        
        print(f"✓ Fetched data from {len(all_data)} sources")
        print(f"✓ Total rows: {len(combined_df)}")
        
        return combined_df
    
    def prepare_data(self, df):
        """Prepare data for training."""
        print("\\nCalculating technical indicators...")
        
        # Calculate indicators per ticker
        all_indicators = []
        for ticker in df['Ticker'].unique():
            ticker_data = df[df['Ticker'] == ticker].copy()
            if len(ticker_data) < 30:
                continue
            indicators = self._calculate_technical_indicators(ticker_data)
            all_indicators.append(indicators)
        
        if not all_indicators:
            raise ValueError("No valid data after calculating indicators.")
        
        combined_indicators = pd.concat(all_indicators, axis=0)
        combined_indicators = combined_indicators.sort_index()
        
        # Select numeric features
        feature_cols = [col for col in combined_indicators.columns 
                       if col not in ['Ticker', 'TickerType']]
        numeric_cols = combined_indicators[feature_cols].select_dtypes(include=[np.number]).columns
        
        # Create targets per ticker
        X_list, y_list = [], []
        for ticker in combined_indicators['Ticker'].unique():
            ticker_data = combined_indicators[combined_indicators['Ticker'] == ticker].copy()
            ticker_data = ticker_data.sort_index()
            
            if len(ticker_data) < 2:
                continue
            
            close_prices = ticker_data['Close'].values if 'Close' in ticker_data.columns else None
            ticker_features = ticker_data[numeric_cols].values
            
            if close_prices is not None:
                next_close = np.roll(close_prices, -1)
                targets = (next_close > close_prices).astype(int)
                
                if len(ticker_features) > 1:
                    X_list.append(ticker_features[:-1])
                    y_list.append(targets[:-1])
        
        if not X_list:
            raise ValueError("No valid samples after processing.")
        
        X = np.vstack(X_list)
        y = np.hstack(y_list)
        
        # Remove NaN/Inf
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isinf(X).any(axis=1))
        X, y = X[valid_mask], y[valid_mask]
        
        if len(X) == 0:
            raise ValueError("No valid samples after cleaning.")
        
        print(f"✓ Initial feature dimension: {X.shape[1]}")
        
        # Standardize and PCA
        print("Standardizing features...")
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Applying PCA (reducing to {self.n_components} components)...")
        X_pca = self.pca.fit_transform(X_scaled)
        
        print(f"✓ Final feature dimension: {X_pca.shape[1]}")
        print(f"✓ Total samples: {len(X_pca)}")
        print(f"✓ Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        return X_pca, y
'''

# Save all files
for filepath, content in files.items():
    with open(filepath, 'w') as f:
        f.write(content)
    print(f"✓ Created: {filepath}")

print("=" * 70)
print("✓ All files created successfully!")
print("\nYour files are ready. You already have:")
print("  - main.py (from earlier)")
print("  - src/qsvm.py (from earlier)")
print("  - src/evaluation.py (from earlier)")
print("\nNow run:")
print("  python3 quick_test.py")
print("  python3 main.py")