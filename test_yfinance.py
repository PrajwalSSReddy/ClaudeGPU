#!/usr/bin/env python3
"""
Test Yahoo Finance connection and diagnose issues
"""
import sys

print("Testing Yahoo Finance connection...")
print("="*70)

# Test 1: Check yfinance version
try:
    import yfinance as yf
    print(f"✓ yfinance version: {yf.__version__}")
except ImportError:
    print("❌ yfinance not installed!")
    sys.exit(1)

# Test 2: Simple download
print("\nTest 1: Simple ticker download (AAPL)...")
try:
    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="1mo")
    if not data.empty:
        print(f"✓ Downloaded {len(data)} rows")
        print(f"  Columns: {list(data.columns)}")
        print(f"  Date range: {data.index[0]} to {data.index[-1]}")
    else:
        print("❌ No data returned (empty DataFrame)")
except Exception as e:
    print(f"❌ Error: {e}")

# Test 3: Multiple tickers
print("\nTest 2: Multiple tickers...")
test_tickers = ['AAPL', 'MSFT', 'BTC-USD']
for ticker_symbol in test_tickers:
    try:
        ticker = yf.Ticker(ticker_symbol)
        data = ticker.history(period="5d")
        if not data.empty:
            print(f"  ✓ {ticker_symbol}: {len(data)} rows")
        else:
            print(f"  ✗ {ticker_symbol}: Empty")
    except Exception as e:
        print(f"  ✗ {ticker_symbol}: {str(e)[:60]}")

# Test 4: Date range download
print("\nTest 3: Date range download...")
try:
    ticker = yf.Ticker("AAPL")
    data = ticker.history(start="2020-01-01", end="2023-12-31")
    if not data.empty:
        print(f"✓ Downloaded {len(data)} rows from date range")
    else:
        print("❌ No data for date range")
except Exception as e:
    print(f"❌ Error: {e}")

# Test 5: Check internet connection
print("\nTest 4: Internet connectivity...")
try:
    import socket
    socket.create_connection(("www.google.com", 80), timeout=5)
    print("✓ Internet connection OK")
except Exception as e:
    print(f"❌ No internet connection: {e}")

# Recommendations
print("\n" + "="*70)
print("RECOMMENDATIONS:")
print("="*70)

print("\nIf tests failed:")
print("1. Update yfinance:")
print("   pip install --upgrade yfinance")
print("\n2. Clear cache:")
print("   rm -rf ~/.cache/py-yfinance")
print("\n3. Try alternative (if yfinance is down):")
print("   - Use synthetic data (main.py will offer this)")
print("   - Wait a few hours and try again")
print("   - Check Yahoo Finance status: https://finance.yahoo.com")

print("\nIf tests passed but main.py fails:")
print("1. The date range may be too old (update to 2023-12-31)")
print("2. Try with period instead:")
print("   ticker.history(period='1y')")
print("="*70)