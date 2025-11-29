"""
Data Overview view for the ML Pairs Trading Dashboard.
This module handles displaying data summary and visualizations.

The Data Overview view provides users with a summary of the loaded data,
including basic statistics, price charts, and correlation analysis.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense
# @generated "[partially]" GPT-4o: Rewrite texts within streamlit components, so that they sound better and are more accurate

import streamlit as st
import pandas as pd # Required
import plotly.graph_objects as go
import plotly.express as px

def show_data_overview() -> None:
    """
    Display data overview and summary statistics.

    This function retrieves price and return data from the session state,
    then renders various visualizations and statistics to provide an overview
    of the data, including:
    - Basic metrics like number of stocks and trading days
    - Price evolution charts
    - Return distribution
    - Correlation matrix

    Returns:
        None
    """
    st.header("📊 Data Overview")

    price_data = st.session_state.price_data
    return_data = st.session_state.return_data

    if price_data is None:
        st.warning("Please load data first using the sidebar configuration.")
        return

    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📈 Number of Stocks", price_data.shape[1])
    with col2:
        st.metric("📅 Trading Days", price_data.shape[0])
    with col3:
        if len(price_data.index) > 0:
            st.metric("🗓️ Date Range", f"{price_data.index[0].strftime('%Y-%m-%d')} to {price_data.index[-1].strftime('%Y-%m-%d')}")
        else:
            st.metric("🗓️ Date Range", "No data available")
    with col4:
        if price_data.size > 0:
            missing_pct = (price_data.isna().sum().sum() / price_data.size) * 100
            st.metric("🕳️ Missing Data", f"{missing_pct:.2f}%")
        else:
            st.metric("🕳️ Missing Data", "N/A")

    # Price chart
    st.subheader("Stock Price Evolution")

    # Select stocks to display
    selected_stocks = st.multiselect(
        "Select stocks to display",
        options=list(price_data.columns),
        default=list(price_data.columns[:5]),
    )

    if selected_stocks:
        # Normalize prices to start at 100 for comparison
        normalized_prices = price_data[selected_stocks].div(price_data[selected_stocks].iloc[0]) * 100

        fig = go.Figure()
        for stock in selected_stocks:
            fig.add_trace(go.Scatter(
                x=normalized_prices.index,
                y=normalized_prices[stock],
                mode='lines',
                name=stock,
                line=dict(width=2)
            ))

        fig.update_layout(
            title="Normalized Stock Prices (Base = 100)",
            xaxis_title="Date",
            yaxis_title="Normalized Price",
            height=500,
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True)

    # Return statistics
    st.subheader("Return Statistics")

    col1, col2 = st.columns(2)

    with col1:
        # Return distribution
        if len(selected_stocks) > 0:
            returns_sample = return_data[selected_stocks].stack().dropna()

            fig = px.histogram(
                x=returns_sample,
                nbins=100,
                title="Daily Returns Distribution",
                labels={'x': 'Daily Returns', 'y': 'Frequency'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Correlation heatmap
        if len(selected_stocks) > 1:
            corr_matrix = return_data[selected_stocks].corr()

            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Correlation Matrix",
                color_continuous_scale="RdBu"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
