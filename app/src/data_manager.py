"""
Data Manager for the ML Pairs Trading Dashboard.

This module is responsible for handling all data operations including
downloading stock data, calculating returns, and providing access to
common datasets.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import pandas as pd
import yfinance as yf


class DataManager:
    """
    Data Manager class for handling stock market data operations.
    
    This class manages downloading, processing, and storing stock market
    data for use in the pairs trading application.
    """

    def __init__(self, start_date: str = '2000-01-01', end_date: Optional[str] = None) -> None:
        """
        Initialize the DataManager with date range for data collection.
        
        Args:
            start_date: Starting date for data collection in 'YYYY-MM-DD' format
            end_date: Ending date for data collection in 'YYYY-MM-DD' format,
                      defaults to current date if not provided
        """
        self.start_date: str = start_date
        self.end_date: str = end_date or datetime.now().strftime('%Y-%m-%d')
        self.price_data: Optional[pd.DataFrame] = None
        self.return_data: Optional[pd.DataFrame] = None
        self.sp500_symbols: Optional[List[str]] = None

    # @generated "[all]" GPT-4o: Make a method that returns a list of some tickers from S&P500
    def get_symbols(self) -> List[str]:
        """
        Get a default list of S&P 500 stock symbols.
        
        Returns:
            List of stock ticker symbols
        """
        symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B',
            'JNJ', 'V', 'WMT', 'JPM', 'MA', 'PG', 'UNH', 'DIS', 'HD', 'PYPL',
            'BAC', 'NFLX', 'ADBE', 'CRM', 'CMCSA', 'XOM', 'VZ', 'KO', 'ABT',
            'PFE', 'T', 'CSCO', 'INTC', 'MRK', 'ORCL', 'WFC', 'CVX', 'TMO'
        ]
        self.sp500_symbols = symbols
        return symbols

    def download_stock_data(self, symbols: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
        """
        Download stock price data from Yahoo Finance.
        
        Args:
            symbols: List of stock symbols to download data for
            
        Returns:
            DataFrame of stock price data or None if download fails
        """
        if symbols is None or len(symbols) == 0:
            print("No symbols provided")
            return None

        print(f"Downloading data for {len(symbols)} stocks from {self.start_date} to {self.end_date}...")

        try:
            raw_data = yf.download(
                symbols,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=True,  # Explicitly set to True for clarity
                group_by='ticker'  # Group by ticker to handle large downloads better
            )

            if raw_data is None or raw_data.empty:
                print("No data returned from Yahoo Finance")
                return None

            # We need to assert raw_data is not None for type checking
            assert raw_data is not None
            price_data = self.extract_close_prices(raw_data, symbols)

            self.price_data = price_data
            return price_data

        except Exception as e:
            print(f"Error downloading data: {e}")
            print(f"Error type: {type(e)}")
            return None

    def calculate_returns(self, price_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculate daily returns from price data.
        
        Args:
            price_data: DataFrame of price data, uses self.price_data if None
            
        Returns:
            DataFrame of daily return data
            
        Raises:
            ValueError: If no price data is available
        """
        if price_data is None:
            price_data = self.price_data

        if price_data is None:
            raise ValueError("No price data available. Download data first.")

        # Calculate daily returns
        return_data = price_data.pct_change().dropna()

        self.return_data = return_data
        return return_data

    # @generated "[partially]" GPT-4o: How do the raw data returned from Yahoo Finance look like and how do I get the closing prices?
    def extract_close_prices(self, raw_data: pd.DataFrame, symbols: List[str]) -> pd.DataFrame:
        """
        Extract close prices from Yahoo Finance data structure.
        
        This function handles different data structures that can be returned by
        Yahoo Finance, including single stock data and multi-stock data with
        different MultiIndex structures.
        
        Args:
            raw_data: Raw data downloaded from Yahoo Finance
            symbols: List of stock symbols
            
        Returns:
            DataFrame containing only the closing prices for each stock
        """
        if len(symbols) == 1:
            # Single stock case
            if isinstance(raw_data.columns, pd.MultiIndex):
                price_data = raw_data['Close'].to_frame()
                price_data.columns = symbols
            else:
                # Handle single stock without MultiIndex
                price_data = raw_data[['Close']].copy()
                price_data.columns = symbols
        else:
            # Multiple stocks case - extract Close prices
            if isinstance(raw_data.columns, pd.MultiIndex):
                # Check if we have the expected structure
                if 'Close' in raw_data.columns.get_level_values(1):
                    # Data is grouped by ticker, then by price type
                    close_columns = [col for col in raw_data.columns if col[1] == 'Close']
                    price_data = raw_data[close_columns]
                    price_data.columns = [col[0] for col in close_columns]  # Use ticker names
                else:
                    # Data is grouped by price type, then by ticker
                    price_data = raw_data['Close']
            else:
                # Fallback: assume Close data
                price_data = raw_data

        # Clean data - use explicit 0/'index' and 1/'columns' for axis
        price_data = price_data.dropna(how='all')  # Remove days with no data
        # Use string '1' instead of integer 1 for axis
        price_data = price_data.dropna(axis=0, how='all')  # Remove stocks with no data

        # Ensure the result is always a DataFrame
        if isinstance(price_data, pd.Series):
            price_data = price_data.to_frame()

        return price_data
