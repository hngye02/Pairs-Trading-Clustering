"""
Trading Strategy view for the ML Pairs Trading Dashboard.
This module handles displaying trading strategy implementation and backtesting.

The Trading Strategy view implements and backtests pairs trading strategies
on selected pairs of stocks identified by the clustering algorithm. It provides
visualizations of trading signals, performance metrics, and portfolio evolution.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense
# @generated "[partially]" GPT-4o: Rewrite texts within streamlit components, so that they sound better and are more accurate

from typing import Dict, Any
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np # Required
import plotly.graph_objects as go
import plotly.express as px # Required
from plotly.subplots import make_subplots

from pairs_trading_core import PairsTradingStrategy, PerformanceAnalyzer

def show_trading_strategy() -> None:
    """
    Display trading strategy implementation and backtesting.

    This function allows users to select pairs of stocks for trading strategy
    backtesting. It visualizes the pair relationships, calculates trading signals,
    simulates trading performance, and displays detailed performance metrics.

    Returns:
        None
    """
    st.header("💰 Trading Strategy")

    if 'clustering_results' not in st.session_state:
        st.warning("Please run clustering analysis first.")
        return

    price_data = st.session_state.price_data
    pairs_list = st.session_state.clustering_results['pairs_list']

    if not pairs_list:
        st.warning("No tradable pairs found. Please adjust clustering parameters.")
        return

    # Select pairs for analysis
    st.subheader("Pair Selection for Detailed Analysis")

    selected_pairs = st.multiselect(
        "Select pairs to analyze",
        options=[f"{pair[0]} - {pair[1]}" for pair in pairs_list],
        default=[f"{pairs_list[0][0]} - {pairs_list[0][1]}"] if pairs_list else []
    )

    if not selected_pairs:
        st.warning("Please select at least one pair for analysis.")
        return

    # Analyze selected pairs
    for pair_name in selected_pairs:
        analyze_trading_pair(pair_name, price_data)

# @generated "[partially]" GPT-4o: How can I display text informing about the data split?
def analyze_trading_pair(pair_name: str, price_data: pd.DataFrame) -> None:
    """
    Analyze a specific trading pair.

    This function configures and executes a pairs trading strategy for a specific
    pair of stocks. It calculates spreads, z-scores, trading signals, and performance
    metrics, then visualizes the results.

    Args:
        pair_name: String in format "StockA - StockB" representing the pair to analyze
        price_data: DataFrame containing price data for all stocks

    Returns:
        None
    """
    stock_a, stock_b = pair_name.split(' - ')
    st.subheader(f"📊 Analysis: {stock_a} vs {stock_b}")

    # Strategy configuration
    st.subheader("Strategy Configuration")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("**Z-Score Threshold**")
        z_threshold = st.slider("Threshold", 1.0, 3.0, 2.0, 0.1, help="Entry/exit signal threshold", key=f"t{stock_a}{stock_b}")
    with col2:
        st.write("**Lookback Window**")
        lookback_days = st.slider("Days", 1, 252, 126, help="Rolling window for z-score calculation", key=f"w{stock_a}{stock_b}")
    with col3:
        st.write("**Initial Capital**")
        initial_capital = st.number_input("Amount ($)", min_value=1000, max_value=1000000, value=10000, step=1000, key=f"i{stock_a}{stock_b}")
    with col4:
        # Show split date info with data statistics
        split_date = st.session_state.get('split_date', datetime(2022, 1, 1))
        split_date_str = split_date.strftime('%Y-%m-%d')
        st.write("**Data Split Information**")
        st.info(f"📊 Formation: Before {split_date_str}")
        st.info(f"💰 Trading: After {split_date_str}")

        # Show actual data counts if available
        if price_data is not None:
            formation_days = len(price_data[price_data.index < pd.to_datetime(split_date)])
            trading_days = len(price_data[price_data.index >= pd.to_datetime(split_date)])
            st.write(f"Formation Days: {formation_days}")
            st.write(f"Trading Days: {trading_days}")

    # Initialize strategy
    strategy = PairsTradingStrategy(
        x_name=stock_a,
        y_name=stock_b,
        z_threshold=z_threshold,
        lookback_window=lookback_days
    )

    # Get price series
    price_a = price_data[stock_a].dropna()
    price_b = price_data[stock_b].dropna()

    # Get split date and use trading period (after split date)
    split_date = st.session_state.get('split_date', datetime(2022, 1, 1))
    trading_start = pd.to_datetime(split_date)
    price_a_analysis = price_a[price_a.index >= trading_start]
    price_b_analysis = price_b[price_b.index >= trading_start]

    # Validate we have enough trading data
    if len(price_a_analysis) < 50 or len(price_b_analysis) < 50:
        st.warning(f"Insufficient trading period data for {stock_a} - {stock_b}. Only {min(len(price_a_analysis), len(price_b_analysis))} days available.")
        return

    # Calculate spread and signals
    spread, beta = strategy.calculate_spread(price_a_analysis, price_b_analysis)

    if spread is None:
        st.error(f"Could not calculate spread for {stock_a} - {stock_b}")
        return

    zscore = strategy.calculate_zscore(spread)
    signals = strategy.generate_signals(zscore)

    # Calculate dollar performance with user-specified initial capital
    dollar_performance = strategy.calculate_dollar_performance(price_a_analysis, price_b_analysis, signals, beta, initial_capital)

    # Calculate strategy returns from dollar performance (daily returns relative to initial capital)
    portfolio_values = dollar_performance['portfolio_value_series']
    strategy_returns = portfolio_values.pct_change().dropna()

    # Validate we have data for analysis
    if len(strategy_returns) == 0:
        st.warning(f"No valid returns calculated for {stock_a} - {stock_b}")
        return

    # Display visualizations
    display_price_comparison(stock_a, stock_b, price_a_analysis, price_b_analysis)
    display_spread_analysis(spread, zscore, z_threshold)
    display_trading_signals(zscore, signals, stock_a, stock_b)
    display_strategy_performance(strategy_returns)

    # Performance metrics
    display_performance_metrics(stock_a, stock_b, dollar_performance, strategy_returns, initial_capital)


def display_price_comparison(stock_a: str, stock_b: str, price_a: pd.Series, price_b: pd.Series) -> None:
    """
    Display price comparison chart.

    Creates and displays a chart comparing normalized price evolution of two stocks.

    Args:
        stock_a: Symbol of the first stock
        stock_b: Symbol of the second stock
        price_a: Price series for the first stock
        price_b: Price series for the second stock

    Returns:
        None
    """
    # Price comparison
    norm_a = price_a / price_a.iloc[0] * 100
    norm_b = price_b / price_b.iloc[0] * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=norm_a.index, y=norm_a, name=stock_a, line={"color": 'blue'}))
    fig.add_trace(go.Scatter(x=norm_b.index, y=norm_b, name=stock_b, line={"color": 'red'}))

    fig.update_layout(
        title=f"Normalized Prices: {stock_a} vs {stock_b}",
        xaxis_title="Date",
        yaxis_title="Normalized Price",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)


def display_spread_analysis(spread: pd.Series, zscore: pd.Series, z_threshold: float) -> None:
    """
    Display spread and z-score analysis.

    Creates and displays a chart showing the spread between two stocks and
    the corresponding z-score with threshold lines.

    Args:
        spread: Series of price spread values
        zscore: Series of z-score values
        z_threshold: Threshold value for trading signals

    Returns:
        None
    """
    # Spread and z-score
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Spread', 'Z-Score'),
        vertical_spacing=0.1
    )

    fig.add_trace(
        go.Scatter(x=spread.index, y=spread, name='Spread', line={"color": 'green'}),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(x=zscore.index, y=zscore, name='Z-Score', line={"color": 'purple'}),
        row=2, col=1
    )

    # Add threshold lines to the z-score subplot
    fig.add_trace(
        go.Scatter(x=zscore.index, y=[z_threshold] * len(zscore.index),
                    mode='lines', line={"dash": 'dash', "color": 'red'},
                    name=f'Z = +{z_threshold}', showlegend=False),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=zscore.index, y=[-z_threshold] * len(zscore.index),
                    mode='lines', line={"dash": 'dash', "color": 'red'},
                    name=f'Z = -{z_threshold}', showlegend=False),
        row=2, col=1
    )

    fig.update_layout(height=400, title_text="Spread Analysis")

    st.plotly_chart(fig, use_container_width=True)

# @generated "[partially]" GPT-4o: How can I plot points where a trade happened?
def display_trading_signals(zscore: pd.Series, signals: pd.Series, stock_a: str, stock_b: str) -> None:
    """
    Display trading signals visualization.

    Creates and displays a chart showing the z-score with overlaid trading signals.

    Args:
        zscore: Series of z-score values
        signals: Series of trading signals (1=buy, -1=sell, 2=close)
        stock_a: Symbol of the first stock
        stock_b: Symbol of the second stock

    Returns:
        None
    """
    # Signals plot
    fig = go.Figure()

    # Plot z-score
    fig.add_trace(go.Scatter(
        x=zscore.index,
        y=zscore,
        name='Z-Score',
        line={"color": 'blue'}
    ))

    # Plot trading signals
    buy_signals = signals[signals == 1]
    sell_signals = signals[signals == -1]
    close_signals = signals[signals == 2]

    if len(buy_signals) > 0:
        fig.add_trace(go.Scatter(
            x=buy_signals.index,
            y=zscore.loc[buy_signals.index],
            mode='markers',
            name=f'Short {stock_a} and Long {stock_b}',
            marker={"color": 'green', "size": 10, "symbol": 'triangle-up'}
        ))

    if len(sell_signals) > 0:
        fig.add_trace(go.Scatter(
            x=sell_signals.index,
            y=zscore.loc[sell_signals.index],
            mode='markers',
            name=f'Long {stock_a} and Short {stock_b}',
            marker={"color": 'red', "size": 10, "symbol": 'triangle-down'}
        ))

    if len(close_signals) > 0:
        fig.add_trace(go.Scatter(
            x=close_signals.index,
            y=zscore.loc[close_signals.index],
            mode='markers',
            name='Exit',
            marker={"color": 'yellow', "size": 10, "symbol": 'x'}
        ))

    fig.update_layout(
        title="Trading Signals",
        xaxis_title="Date",
        yaxis_title="Z-Score",
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)


def display_strategy_performance(strategy_returns: pd.Series) -> None:
    """
    Display strategy performance visualization.

    Creates and displays a chart showing the cumulative returns of the strategy.

    Args:
        strategy_returns: Series of daily strategy returns

    Returns:
        None
    """
    # Strategy performance
    cumulative_returns = (1 + strategy_returns).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cumulative_returns.index,
        y=cumulative_returns,
        name='Strategy Returns',
        line={"color": 'green'}
    ))

    fig.update_layout(
        title="Cumulative Strategy Returns",
        xaxis_title="Date",
        yaxis_title="Cumulative Return",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)


def display_performance_metrics(stock_a: str, stock_b: str,
                           dollar_performance: Dict[str, Any],
                           strategy_returns: pd.Series,
                           initial_capital: float) -> None:
    """
    Display detailed performance metrics.

    Calculates and displays various performance metrics for the trading strategy,
    including dollar-based performance, portfolio evolution, and risk metrics.

    Args:
        stock_a: Symbol of the first stock
        stock_b: Symbol of the second stock
        dollar_performance: Dictionary containing dollar-based performance data
        strategy_returns: Series of daily strategy returns
        initial_capital: Initial investment amount

    Returns:
        None
    """
    metrics = PerformanceAnalyzer.calculate_metrics(strategy_returns)

    if not metrics:
        return

    st.subheader("📊 Performance Metrics")

    # Dollar-based performance section
    st.write("**💰 Dollar-Based Performance**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Initial Capital", f"${dollar_performance['initial_capital']:,.0f}")
    with col2:
        st.metric("Final Value", f"${dollar_performance['final_value']:,.0f}")
    with col3:
        st.metric("Dollar Return", f"${dollar_performance['total_return_dollars']:,.0f}")
    with col4:
        st.metric("Max Drawdown ($)", f"${dollar_performance['max_drawdown_dollars']:,.0f}")

    # Display portfolio value evolution
    display_portfolio_evolution(dollar_performance, initial_capital, stock_a, stock_b)

    # Trading details
    if dollar_performance['trades']:
        display_trading_details(dollar_performance, stock_a, stock_b)

    # Percentage-based performance section
    display_percentage_performance(metrics)


def display_portfolio_evolution(dollar_performance: Dict[str, Any],
                           initial_capital: float,
                           stock_a: str,
                           stock_b: str) -> None:
    """
    Display portfolio value evolution and position breakdown.

    Creates and displays charts showing the evolution of portfolio value
    and the breakdown of positions in each stock and cash.

    Args:
        dollar_performance: Dictionary containing dollar-based performance data
        initial_capital: Initial investment amount
        stock_a: Symbol of the first stock
        stock_b: Symbol of the second stock

    Returns:
        None
    """
    if len(dollar_performance['portfolio_value_series']) > 0:
        col1, col2 = st.columns(2)

        with col1:
            # Portfolio value over time
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dollar_performance['portfolio_value_series'].index,
                y=dollar_performance['portfolio_value_series'],
                name='Portfolio Value',
                line={"color": 'green', "width": 2}
            ))

            # Add initial capital line
            fig.add_hline(y=initial_capital, line_dash="dash", line_color="gray",
                         annotation_text=f"Initial: ${initial_capital:,.0f}")

            fig.update_layout(
                title="Portfolio Value Evolution",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Position breakdown
            fig = go.Figure()

            # Add position values
            fig.add_trace(go.Scatter(
                x=dollar_performance['position_value_x_series'].index,
                y=dollar_performance['position_value_x_series'],
                name=f'{stock_a} Position',
                line={"color": 'blue'}
            ))

            fig.add_trace(go.Scatter(
                x=dollar_performance['position_value_y_series'].index,
                y=dollar_performance['position_value_y_series'],
                name=f'{stock_b} Position',
                line={"color": 'red'}
            ))

            fig.add_trace(go.Scatter(
                x=dollar_performance['cash_series'].index,
                y=dollar_performance['cash_series'],
                name='Cash Position',
                line={"color": 'orange'}
            ))

            fig.update_layout(
                title="Position Breakdown",
                xaxis_title="Date",
                yaxis_title="Position Value ($)",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

# @generated "[partially]" GPT-4o: How should I format the metrics?
def display_trading_details(dollar_performance: Dict[str, Any],
                       stock_a: str,
                       stock_b: str) -> None:
    """
    Display detailed trading information.

    Shows summary metrics of trading activity and provides an expandable
    section with a detailed trade log.

    Args:
        dollar_performance: Dictionary containing dollar-based performance data
        stock_a: Symbol of the first stock
        stock_b: Symbol of the second stock

    Returns:
        None
    """
    st.write("**📋 Trading Details**")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Number of Trades", len(dollar_performance['trades']))
    with col2:
        st.metric("Final Cash", f"${dollar_performance['final_cash']:,.0f}")
    with col3:
        st.metric(f"Final {stock_a} Value", f"${dollar_performance['final_position_x']:,.0f}")
    with col4:
        st.metric(f"Final {stock_b} Value", f"${dollar_performance['final_position_y']:,.0f}")

    # Display trade log in expandable section
    with st.expander("📊 View Trade Log"):
        trades_df = pd.DataFrame(dollar_performance['trades'])
        if not trades_df.empty:
            # Format the dataframe for better display
            display_trades = trades_df.copy()
            display_trades['date'] = pd.to_datetime(display_trades['date']).dt.strftime('%Y-%m-%d')

            # Round dollar amounts for display
            for col in ['price_x', 'price_y', 'dollar_amount_x', 'dollar_amount_y', 'exit_value_x', 'exit_value_y']:
                if col in display_trades.columns:
                    display_trades[col] = display_trades[col].round(2)

            # Format shares to 2 decimal places
            for col in ['shares_x', 'shares_y']:
                if col in display_trades.columns:
                    display_trades[col] = display_trades[col].round(2)

            st.dataframe(display_trades, use_container_width=True)

# @generated "[all]" GPT-4o: Display information from metrics
def display_percentage_performance(metrics: Dict[str, float]) -> None:
    """
    Display percentage-based performance metrics.

    Shows various performance metrics organized into categories such as
    core performance, risk-adjusted metrics, risk metrics, etc.

    Args:
        metrics: Dictionary containing performance metrics

    Returns:
        None
    """
    # Percentage-based performance section
    st.write("**📈 Percentage-Based Performance**")

    # Core Performance Metrics
    st.write("*Core Performance*")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Return", f"{metrics.get('total_return', 0):.2%}")
    with col2:
        st.metric("CAGR", f"{metrics.get('cagr', 0):.2%}")
    with col3:
        st.metric("Volatility", f"{metrics.get('volatility', 0):.2%}")
    with col4:
        st.metric("Expected Return", f"{metrics.get('expected_return', 0):.2%}")

    # Risk-Adjusted Metrics
    st.write("*Risk-Adjusted Performance*")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Sharpe Ratio", f"{metrics.get('sharpe', 0):.3f}")
    with col2:
        st.metric("Sortino Ratio", f"{metrics.get('sortino', 0):.3f}")
    with col3:
        st.metric("Calmar Ratio", f"{metrics.get('calmar', 0):.3f}")
    with col4:
        if 'information_ratio' in metrics:
            st.metric("Information Ratio", f"{metrics.get('information_ratio', 0):.3f}")
        else:
            st.metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")

    # Risk Metrics
    st.write("*Risk Metrics*")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0):.2%}")
    with col2:
        st.metric("Avg Drawdown", f"{metrics.get('avg_drawdown', 0):.2%}")
    with col3:
        st.metric("VaR (95%)", f"{metrics.get('var', 0):.2%}")
    with col4:
        st.metric("CVaR (95%)", f"{metrics.get('cvar', 0):.2%}")

    # Distribution Metrics
    st.write("*Return Distribution*")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Skewness", f"{metrics.get('skewness', 0):.3f}")
    with col2:
        st.metric("Kurtosis", f"{metrics.get('kurtosis', 0):.3f}")
    with col3:
        st.metric("Win Rate", f"{metrics.get('win_rate', 0):.2%}")
    with col4:
        st.metric("Win/Loss Ratio", f"{metrics.get('win_loss_ratio', 0):.2f}")
