"""
Distance Analysis view for the ML Pairs Trading Dashboard.
This module handles displaying distance metrics analysis.

The Distance Analysis view calculates and visualizes different distance metrics
between stock return series, which are essential for identifying potential pairs
for trading.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense
# @generated "[partially]" GPT-4o: Rewrite texts within streamlit components, so that they sound better and are more accurate

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from pairs_trading_core import DistanceMetrics

def show_distance_analysis() -> None:
    """
    Display distance metrics analysis.

    This function calculates and visualizes different distance metrics
    between stock return series using the formation period data (before
    the split date). It shows heatmaps for each distance metric and
    a comparison of distance distributions.

    Returns:
        None
    """
    st.header("🔍 Distance Analysis")

    return_data = st.session_state.return_data

    if return_data is None:
        st.warning("Please load data first.")
        return

    # Check if split date is configured
    split_date = st.session_state.get('split_date')
    if split_date is None:
        st.warning("Please configure the split date in the sidebar first.")
        return

    # Configuration
    st.subheader("Formation Period Analysis")

    # Show split date information
    st.info(f"📊 Using formation period: Data from {return_data.index[0].strftime('%Y-%m-%d')} to {split_date.strftime('%Y-%m-%d')}")

    col1, col2 = st.columns(2)
    with col1:
        distance_metrics = st.multiselect(
            "Distance Metrics",
            ["Euclidean (SSD)", "PCA-based", "Partial Correlation"],
            default=["Euclidean (SSD)", "PCA-based", "Partial Correlation"]
        )
    with col2:
        st.write("**Formation Period Details**")
        st.write(f"Split Date: {split_date.strftime('%Y-%m-%d')}")
        # Filter data for formation period (before split date)
        formation_returns = return_data[return_data.index < pd.to_datetime(split_date)]
        st.write(f"Formation Days: {len(formation_returns)}")

    if not distance_metrics:
        st.warning("Please select at least one distance metric.")
        return

    # Use formation period data (before split date)
    period_returns = return_data[return_data.index < pd.to_datetime(split_date)]

    if len(period_returns) < 50:
        st.error("Insufficient data for the selected period.")
        return

    # Calculate distance matrices
    distance_matrices = {}

    with st.spinner("Calculating distance matrices..."):
        if "Euclidean (SSD)" in distance_metrics:
            distance_matrices["Euclidean"] = DistanceMetrics.euclidean_distance(period_returns)

        if "PCA-based" in distance_metrics:
            distance_matrices["PCA"] = DistanceMetrics.pca_euclidean_distance(period_returns)

        if "Partial Correlation" in distance_metrics:
            distance_matrices["Partial Correlation"] = DistanceMetrics.partial_correlation_distance(period_returns)

    # Display distance matrices
    if len(distance_matrices) > 0:
        st.subheader("Distance Matrices Heatmaps")

        cols = st.columns(len(distance_matrices))

        for i, (metric_name, dist_matrix) in enumerate(distance_matrices.items()):
            with cols[i]:
                fig = px.imshow(
                    dist_matrix,
                    title=f"{metric_name} Distance",
                    aspect="equal",
                    color_continuous_scale="Viridis"
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        # Distance distribution comparison
        st.subheader("Distance Distribution Comparison")

        fig = go.Figure()

        for metric_name, dist_matrix in distance_matrices.items():
            # Get upper triangle distances (excluding diagonal)
            upper_triangle = np.triu(dist_matrix.values, k=1)
            distances = upper_triangle[upper_triangle > 0]

            fig.add_trace(go.Histogram(
                x=distances,
                name=metric_name,
                opacity=0.7,
                nbinsx=50
            ))

        fig.update_layout(
            title="Distribution of Pairwise Distances",
            xaxis_title="Distance",
            yaxis_title="Frequency",
            barmode='overlay',
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

        # Store distance matrices in session state for clustering
        st.session_state.distance_matrices = distance_matrices
        st.session_state.analysis_returns = period_returns
