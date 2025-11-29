"""
Clustering Results view for the ML Pairs Trading Dashboard.
This module handles displaying clustering analysis results.

The Clustering Results view runs and visualizes clustering algorithms on 
distance matrices to identify groups of similar stocks and potential
trading pairs.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense
# @generated "[partially]" GPT-4o: Rewrite texts within streamlit components, so that they sound better and are more accurate

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from pairs_trading_core import StockClustering

# @generated "[partially]" GPT-4o: Can you format the components, so they fit and arent too big or small?
def show_clustering_results() -> None:
    """
    Display clustering analysis results.
    
    This function runs the OPTICS clustering algorithm on selected distance
    matrices and visualizes the results. It shows clustering summaries,
    visualizations of cluster assignments, and lists of tradable pairs.
    
    Returns:
        None
    """
    st.header("🎯 Clustering Results")

    if 'distance_matrices' not in st.session_state:
        st.warning("Please run distance analysis first.")
        return

    distance_matrices = st.session_state.distance_matrices

    # Clustering configuration
    st.subheader("Clustering Configuration")

    # Show information about data used
    split_date = st.session_state.get('split_date')
    if split_date:
        st.info(f"📊 Clustering will be performed using formation period data (before {split_date.strftime('%Y-%m-%d')})")

    col1, col2, col3 = st.columns(3)
    with col1:
        selected_metric = st.selectbox(
            "Distance Metric for Clustering",
            list(distance_matrices.keys())
        )
    with col2:
        min_samples = st.slider("Min Samples", 2, 10, 3)
    with col3:
        xi = st.slider("Xi Parameter", 0.01, 0.2, 0.05, 0.01)

    if st.button("🎯 Run Clustering Analysis"):
        with st.spinner("Running OPTICS clustering..."):
            # Initialize clustering
            clusterer = StockClustering(
                min_samples=min_samples,
                xi=xi,
            )

            # Get distance matrix
            dist_matrix = distance_matrices[selected_metric]

            # Perform clustering
            labels = clusterer.fit_predict(dist_matrix)

            # Get clustering summary
            stock_symbols = list(dist_matrix.index)
            summary = clusterer.get_cluster_summary()
            pairs_list = clusterer.get_cluster_pairs(stock_symbols)

            # Store results
            st.session_state.clustering_results = {
                'labels': labels,
                'summary': summary,
                'pairs_list': pairs_list,
                'clusterer': clusterer,
                'stock_symbols': stock_symbols
            }

    # Display clustering results
    if 'clustering_results' not in st.session_state:
        return

    results = st.session_state.clustering_results
    labels = results['labels']
    summary = results['summary']
    pairs_list = results['pairs_list']
    stock_symbols = results['stock_symbols']

    # Clustering summary
    st.subheader("Clustering Summary")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Number of Clusters", summary['n_clusters'])
    with col2:
        st.metric("🔍 Tradable Pairs", len(pairs_list))
    with col3:
        st.metric("📊 Avg Cluster Size", f"{summary['avg_cluster_size']:.1f}")
    with col4:
        st.metric("🚫 Noise Points", summary['n_noise_points'])

    # Cluster visualization
    col1, col2 = st.columns(2)

    with col1:
        # Cluster sizes distribution
        if summary['cluster_sizes']:
            fig = px.bar(
                x=range(len(summary['cluster_sizes'])),
                y=summary['cluster_sizes'],
                title="Cluster Sizes",
                labels={'x': 'Cluster ID', 'y': 'Number of Stocks'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Cluster assignment visualization
        cluster_df = pd.DataFrame({
            'Stock': stock_symbols,
            'Cluster': labels
        })

        # Color map for clusters
        unique_clusters = sorted([c for c in np.unique(labels) if c != -1])
        colors = px.colors.qualitative.Set3

        fig = go.Figure()

        for i, cluster_id in enumerate(unique_clusters):
            cluster_stocks = cluster_df[cluster_df['Cluster'] == cluster_id]['Stock']
            fig.add_trace(go.Scatter(
                x=[i] * len(cluster_stocks),
                y=list(range(len(cluster_stocks))),
                mode='markers+text',
                text=cluster_stocks,
                textposition="middle right",
                name=f'Cluster {cluster_id}',
                marker={"size": 10, "color": colors[i % len(colors)]}
            ))

        # Add noise points
        noise_stocks = cluster_df[cluster_df['Cluster'] == -1]['Stock']
        if len(noise_stocks) > 0:
            fig.add_trace(go.Scatter(
                x=[len(unique_clusters)] * len(noise_stocks),
                y=list(range(len(noise_stocks))),
                mode='markers+text',
                text=noise_stocks,
                textposition="middle right",
                name='Noise',
                marker={"size": 10, "color": 'gray'}
            ))

        fig.update_layout(
            title="Stock Cluster Assignments",
            xaxis_title="Cluster",
            yaxis_title="Stock Index",
            height=400,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

    # Show some example pairs
    st.subheader("Tradable Pairs")

    if pairs_list:
        # Display first 20 pairs
        pairs_df = pd.DataFrame(pairs_list, columns=['Stock A', 'Stock B'])
        pairs_df['Pair ID'] = range(1, len(pairs_df) + 1)
        pairs_df = pairs_df[['Pair ID', 'Stock A', 'Stock B']]

        st.dataframe(pairs_df, use_container_width=True)
