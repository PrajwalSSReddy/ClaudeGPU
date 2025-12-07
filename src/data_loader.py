"""
Data loader for financial market prediction.
Fetches S&P 500 stocks, cryptocurrencies, forex pairs, and FRED economic indicators.
Matches conference paper requirements.
Fixed version with better Yahoo Finance error handling.
"""
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
import time
warnings.filterwarnings('ignore')

class DataLoader:
    """
    Loads and prepares financial data matching conference paper.
    """
    
    def __init__(self, start_date='2020-01-01', end_date='2023-12-31', n_components=8):
        """
        Initialize data loader.
        
        Args:
            start_date: Start date for data fetching
            end_date: End date for data fetching (updated to 2023-12-31 for more data)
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
        if 'Volume' in df.columns and df['Volume'].notna().any():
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
        rs = gain / (loss + 1e-10)  # Add small epsilon to avoid division by zero
        indicators['RSI'] = 100 - (100 / (1 + rs))
        
        # Rate of Change (ROC)
        indicators['ROC'] = df['Close'].pct_change(periods=10) * 100
        
        # Momentum
        indicators['Momentum'] = df['Close'].diff(10)
        
        # Stochastic Oscillator
        low_14 = df['Low'].rolling(window=14).min()
        high_14 = df['High'].rolling(window=14).max()
        denom = high_14 - low_14
        denom = denom.replace(0, 1e-10)  # Avoid division by zero
        indicators['Stochastic'] = 100 * ((df['Close'] - low_14) / denom)
        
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
        indicators['Williams_R'] = -100 * ((high_14 - df['Close']) / denom)
        
        # Fill NaN values
        indicators = indicators.bfill().ffill().fillna(0)
        
        return indicators
    
    def _fetch_ticker_data(self, ticker, ticker_type='stock', max_retries=3):
        """
        Fetch data for a single ticker with retry logic.
        
        Args:
            ticker: Ticker symbol
            ticker_type: Type of ticker ('stock', 'crypto', 'forex', 'indicator')
            max_retries: Maximum number of retry attempts
            
        Returns:
            DataFrame with OHLCV data or None
        """
        for attempt in range(max_retries):
            try:
                # Add delay between retries to avoid rate limiting
                if attempt > 0:
                    time.sleep(2)
                
                # Use Ticker object for better error handling
                ticker_obj = yf.Ticker(ticker)
                data = ticker_obj.history(start=self.start_date, end=self.end_date, auto_adjust=False)
                
                if data.empty:
                    continue
                
                # Ensure we have required columns
                required_cols = ['Open', 'High', 'Low', 'Close']
                if not all(col in data.columns for col in required_cols):
                    continue
                
                # Rename columns if needed (yfinance sometimes returns different names)
                data = data.rename(columns={
                    'Open': 'Open',
                    'High': 'High', 
                    'Low': 'Low',
                    'Close': 'Close',
                    'Volume': 'Volume'
                })
                
                # Add ticker identifier
                data['Ticker'] = ticker
                data['TickerType'] = ticker_type
                
                # Ensure Volume column exists
                if 'Volume' not in data.columns:
                    data['Volume'] = 0
                
                print(f"  ✓ {ticker}: {len(data)} rows")
                return data[['Open', 'High', 'Low', 'Close', 'Volume', 'Ticker', 'TickerType']]
                
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"  ✗ {ticker}: Failed after {max_retries} attempts")
                continue
        
        return None
    
    def fetch_data(self):
        """
        Fetch all financial data from multiple sources with better error handling.
        
        Returns:
            Combined DataFrame with all data
        """
        print("Fetching S&P 500 stocks...")
        stock_data = []
        for ticker in self.stocks:
            data = self._fetch_ticker_data(ticker, 'stock')
            if data is not None:
                stock_data.append(data)
        
        print(f"Stocks fetched: {len(stock_data)}/{len(self.stocks)}")
        
        print("\nFetching cryptocurrencies...")
        crypto_data = []
        for ticker in self.cryptos:
            data = self._fetch_ticker_data(ticker, 'crypto')
            if data is not None:
                crypto_data.append(data)
        
        print(f"Cryptos fetched: {len(crypto_data)}/{len(self.cryptos)}")
        
        print("\nFetching forex pairs...")
        forex_data = []
        for ticker in self.forex:
            data = self._fetch_ticker_data(ticker, 'forex')
            if data is not None:
                forex_data.append(data)
        
        print(f"Forex fetched: {len(forex_data)}/{len(self.forex)}")
        
        print("\nFetching FRED economic indicators...")
        fred_data = []
        for ticker, name in self.fred_indicators.items():
            data = self._fetch_ticker_data(ticker, 'indicator')
            if data is not None:
                fred_data.append(data)
        
        print(f"Indicators fetched: {len(fred_data)}/{len(self.fred_indicators)}")
        
        # Combine all data
        all_data = []
        if stock_data:
            all_data.extend(stock_data)
        if crypto_data:
            all_data.extend(crypto_data)
        if forex_data:
            all_data.extend(forex_data)
        if fred_data:
            all_data.extend(fred_data)
        
        if not all_data:
            print("\n" + "="*70)
            print("ERROR: Could not fetch any data!")
            print("="*70)
            print("\nPossible solutions:")
            print("1. Check internet connection: ping -c 3 google.com")
            print("2. Yahoo Finance may be temporarily down. Try again in a few minutes.")
            print("3. Update yfinance: pip install --upgrade yfinance")
            print("4. Use alternative: Generate synthetic data (see below)")
            print("="*70)
            raise ValueError("No data could be fetched. See error messages above for solutions.")
        
        # Combine into single DataFrame
        combined_df = pd.concat(all_data, axis=0, ignore_index=False)
        combined_df = combined_df.sort_index()
        
        print(f"\n✓ Successfully fetched data from {len(all_data)} sources")
        print(f"✓ Total rows: {len(combined_df)}")
        print(f"✓ Date range: {combined_df.index.min()} to {combined_df.index.max()}")
        
        return combined_df
    
    def prepare_data(self, df):
        """Prepare data for training: calculate technical indicators, combine features, apply PCA."""
        print("\nCalculating technical indicators...")
        
        # Calculate indicators per ticker
        all_indicators = []
        for ticker in df['Ticker'].unique():
            ticker_data = df[df['Ticker'] == ticker].copy()
            if len(ticker_data) < 30:
                print(f"  Skipping {ticker}: insufficient data ({len(ticker_data)} rows)")
                continue
            
            indicators = self._calculate_technical_indicators(ticker_data)
            all_indicators.append(indicators)
            print(f"  ✓ {ticker}: {len(indicators)} samples")
        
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
        
        print(f"\n✓ Calculated technical indicators")
        print(f"✓ Initial feature dimension: {X.shape[1]}")
        
        # Standardize and PCA
        print("\nStandardizing features...")
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Applying PCA (reducing to {self.n_components} components)...")
        X_pca = self.pca.fit_transform(X_scaled)
        
        print(f"✓ Final feature dimension: {X_pca.shape[1]}")
        print(f"✓ Total samples: {len(X_pca)}")
        print(f"✓ Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        return X_pca, y
    
    def generate_synthetic_data(self, n_samples=1000):
        """
        Generate synthetic financial data for testing when Yahoo Finance fails.
        This is a fallback method only - NOT for production use.
        """
        print("\n⚠️  Generating synthetic data (fallback mode)")
        print("   This is for TESTING ONLY - not real market data!")
        
        np.random.seed(42)
        
        # Generate synthetic price data
        n_tickers = len(self.stocks) + len(self.cryptos)
        samples_per_ticker = n_samples // n_tickers
        
        all_data = []
        for i, ticker in enumerate(self.stocks + self.cryptos):
            # Generate realistic-looking price movement
            prices = 100 * np.exp(np.cumsum(np.random.randn(samples_per_ticker) * 0.02))
            dates = pd.date_range(start=self.start_date, periods=samples_per_ticker, freq='D')
            
            df = pd.DataFrame({
                'Open': prices * (1 + np.random.randn(samples_per_ticker) * 0.01),
                'High': prices * (1 + np.abs(np.random.randn(samples_per_ticker) * 0.02)),
                'Low': prices * (1 - np.abs(np.random.randn(samples_per_ticker) * 0.02)),
                'Close': prices,
                'Volume': np.random.randint(1000000, 10000000, samples_per_ticker),
                'Ticker': ticker,
                'TickerType': 'stock' if ticker in self.stocks else 'crypto'
            }, index=dates)
            
            all_data.append(df)
        
        combined_df = pd.concat(all_data, axis=0)
        combined_df = combined_df.sort_index()
        
        print(f"✓ Generated {len(combined_df)} synthetic samples")
        return combined_df