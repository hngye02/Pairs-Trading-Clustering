"""
ML Pairs Trading Dashboard using a Clustering-based Approach.
Main Streamlit application entry point.

This module serves as the main entry point for the Streamlit application.
It handles the initialization of the dashboard, manages the session state,
and organizes the different views of the application into tabs.
"""

# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense

from pathlib import Path
import sys

import streamlit as st

# Import modules
from data_manager import DataManager
from data_loader import setup_data_yahoo
from views.clustering_results import show_clustering_results
from views.data_overview import show_data_overview
from views.distance_analysis import show_distance_analysis
from views.trading_strategy import show_trading_strategy

# @generated "[all]" Github Copilot GPT-4o: How can I fix imports?
# Add the `semestral` directory to the Python path
sys.path.append(str(Path(__file__).resolve().parents[2]))


def main() -> None:
    """
    Main application entry point.
    
    This function sets up the Streamlit page configuration, initializes the session state,
    configures the sidebar, and renders the main dashboard tabs.
    
    Returns:
        None
    """
    st.set_page_config(
        page_title="ML Pairs Trading Dashboard",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🎯 Machine Learning Pairs Trading: Clustering-based Approach")
    st.markdown("---")

    # Initialize session state
    if 'data_manager' not in st.session_state:
        st.session_state.data_manager = DataManager()
    if 'price_data' not in st.session_state:
        st.session_state.price_data = None
    if 'return_data' not in st.session_state:
        st.session_state.return_data = None
    if 'auto_loaded' not in st.session_state:
        st.session_state.auto_loaded = False

    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")

    # Data source selection
    data_source = st.sidebar.selectbox(
        "Select Data Source",
        ["Yahoo Finance"]
    )

    if data_source == "Yahoo Finance":
        setup_data_yahoo()

    # Main dashboard sections
    if st.session_state.price_data is not None:

        # Create tabs for different analyses
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Data Overview", 
            "🔍 Distance Analysis", 
            "🎯 Clustering Results", 
            "💰 Trading Strategy", 
        ])

        with tab1:
            show_data_overview()

        with tab2:
            show_distance_analysis()

        with tab3:
            show_clustering_results()

        with tab4:
            show_trading_strategy()


if __name__ == "__main__":
    main()
