"""
Data loading functionality for the ML Pairs Trading Dashboard.
This module handles all data source configuration and loading.

This module provides functions for configuring data sources and loading
stock market data into the application. It handles user interface elements
for data selection and triggers data fetching operations.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense

from __future__ import annotations

import re
from datetime import datetime, date
from typing import List, Optional

import streamlit as st
import pandas as pd  # Required for session state data access

from data_manager import DataManager # Required

def setup_data_yahoo() -> None:
    """
    Setup real market data from Yahoo Finance.
    
    Creates sidebar UI elements for configuring data downloading from Yahoo Finance,
    including date range selection, symbol selection, and data loading buttons.
    
    Returns:
        None
    """
    st.sidebar.subheader("Real Data Configuration")

    # Date range selection
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=datetime(2020, 1, 1),
            min_value=datetime(2000, 1, 1),
            max_value=datetime.now()
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=datetime.now(),
            min_value=start_date,
            max_value=datetime.now()
        )

    # Data split date selection
    st.sidebar.subheader("📊 Data Split Configuration")
    split_date = st.sidebar.date_input(
        "Formation/Trading Split Date",
        value=datetime(2022, 1, 1),
        min_value=start_date,
        max_value=end_date,
        help="Data before this date will be used for distance analysis and clustering. Data after will be used for trading."
    )

    # Store split_date in session state for access in other functions
    st.session_state.split_date = split_date

    # Symbol selection method
    symbol_method = st.sidebar.radio(
        "Symbol Selection Method",
        ["Default S&P 500 (Limited)", "Upload Symbols File", "Enter Symbols Manually"]
    )

    symbols = None
    if symbol_method == "Upload Symbols File":
        uploaded_file = st.sidebar.file_uploader(
            "Upload text file with symbols (one per line)",
            type=['txt', 'csv'],
            help="Upload a text file containing stock symbols, one symbol per line"
        )

        if uploaded_file:
            content = uploaded_file.read().decode('utf-8')
            symbols = [line.strip().upper() for line in content.splitlines() if line.strip()]

    elif symbol_method == "Enter Symbols Manually":
        symbols_text = st.sidebar.text_area(
            "Enter symbols (comma or newline separated)",
            value="AAPL,MSFT,GOOGL,AMZN,TSLA,META,NVDA,JPM,V,WMT",
            help="Enter stock symbols separated by commas or newlines"
        )

        if symbols_text:
            # Parse symbols from text
            symbols = [s.strip().upper() for s in re.split('[,\n\r]+', symbols_text) if s.strip()]
            st.sidebar.write(f"Found {len(symbols)} symbols:")
            st.sidebar.code(', '.join(symbols[:10]) + ('...' if len(symbols) > 10 else ''))

    # Load data button
    if st.sidebar.button("📥 Load Market Data"):
        load_data_clicked(symbol_method=symbol_method, symbols=symbols, start_date=start_date, end_date=end_date)


def load_data_clicked(symbol_method: str, symbols: Optional[List[str]],
                   start_date: date,
                   end_date: date) -> None:
    """
    Handle the load data button click event.
    
    Triggers the data loading process based on user selections and updates
    the session state with the loaded data.
    
    Args:
        symbol_method: The method used to select stock symbols
        symbols: List of stock symbols to download data for
        start_date: Starting date for data download
        end_date: Ending date for data download
        
    Returns:
        None
    """
    dm = st.session_state.data_manager
    dm.start_date = start_date.strftime('%Y-%m-%d')
    dm.end_date = end_date.strftime('%Y-%m-%d')
    with st.spinner("Loading market data..."):
        # Download data based on selected method
        if symbol_method == "Default S&P 500 (Limited)":
            price_data = dm.download_stock_data(symbols=dm.get_symbols())
        elif symbols:
            price_data = dm.download_stock_data(symbols=symbols)
        else:
            st.sidebar.error("Please provide symbols or upload a file first")
            return
        if price_data is not None and len(price_data) > 0:
            st.session_state.price_data = price_data
            st.session_state.return_data = dm.calculate_returns()
            st.sidebar.success(f"✅ Loaded data for {price_data.shape[1]} stocks")
