"""
Tests
"""

import pytest
import pandas as pd
import numpy as np

from src.data_manager import DataManager
from src.pairs_trading_core import (
    DistanceMetrics,
    StockClustering,
    PairsTradingStrategy,
    PerformanceAnalyzer
)

# DataManager Tests
def test_data_manager_init():
    """Test DataManager initialization with default parameters."""
    dm = DataManager()
    assert dm.start_date == '2000-01-01'
    assert dm.end_date is not None
    assert dm.price_data is None
    assert dm.return_data is None

def test_data_manager_init_with_params():
    """Test DataManager initialization with custom parameters."""
    dm = DataManager(start_date='2020-01-01', end_date='2021-01-01')
    assert dm.start_date == '2020-01-01'
    assert dm.end_date == '2021-01-01'

def test_data_manager_get_symbols():
    """Test that get_symbols returns a non-empty list of symbols."""
    dm = DataManager()
    symbols = dm.get_symbols()
    assert isinstance(symbols, list)
    assert len(symbols) > 0
    assert all(isinstance(s, str) for s in symbols)

def test_calculate_returns_with_empty_data():
    """Test calculate_returns raises ValueError with empty data."""
    dm = DataManager()
    with pytest.raises(ValueError):
        dm.calculate_returns()

# DistanceMetrics Tests
def test_euclidean_distance():
    """Test euclidean distance calculation with a simple DataFrame."""
    # Create a simple DataFrame with 3 stocks and 5 days
    data = pd.DataFrame({
        'A': [1, 2, 3, 4, 5],
        'B': [2, 3, 4, 5, 6],
        'C': [5, 6, 7, 8, 9]
    })

    # Calculate distances
    distances = DistanceMetrics.euclidean_distance(data)

    # Check shape and properties
    assert isinstance(distances, pd.DataFrame)
    assert distances.shape == (3, 3)
    assert list(distances.index) == ['A', 'B', 'C']
    assert list(distances.columns) == ['A', 'B', 'C']

    # Diagonal should be zeros (distance to self)
    assert all(distances.loc[s, s] == 0 for s in ['A', 'B', 'C'])

    # Should be symmetric
    assert distances.loc['A', 'B'] == distances.loc['B', 'A']
    assert distances.loc['A', 'C'] == distances.loc['C', 'A']
    assert distances.loc['B', 'C'] == distances.loc['C', 'B']

def test_pca_euclidean_distance():
    """Test PCA euclidean distance calculation with a simple DataFrame."""
    # Create a simple DataFrame with 3 stocks and 10 days
    data = pd.DataFrame({
        'A': np.random.normal(0, 1, 10),
        'B': np.random.normal(0, 1, 10),
        'C': np.random.normal(0, 1, 10)
    })

    # Calculate distances with fewer components than stocks
    distances = DistanceMetrics.pca_euclidean_distance(data, n_components=2)

    # Check basic properties
    assert isinstance(distances, pd.DataFrame)
    assert distances.shape == (3, 3)
    assert list(distances.index) == ['A', 'B', 'C']
    assert list(distances.columns) == ['A', 'B', 'C']

def test_partial_correlation_distance():
    """Test partial correlation distance calculation."""
    # Create a simple DataFrame with 3 stocks and 10 days
    data = pd.DataFrame({
        'A': np.random.normal(0, 1, 10),
        'B': np.random.normal(0, 1, 10),
        'C': np.random.normal(0, 1, 10)
    })

    # Calculate distances
    distances = DistanceMetrics.partial_correlation_distance(data)

    # Check basic properties
    assert isinstance(distances, pd.DataFrame)
    assert distances.shape == (3, 3)
    assert 0 <= distances.values.min() <= 1  # Distances should be between 0 and 1
    assert 0 <= distances.values.max() <= 1

# StockClustering Tests
def test_stock_clustering_init():
    """Test StockClustering initialization."""
    clustering = StockClustering(min_samples=3, xi=0.1, min_cluster_size=2)
    assert clustering.min_samples == 3
    assert clustering.xi == 0.1
    assert clustering.min_cluster_size == 2
    assert clustering.clusterer is None
    assert clustering.labels_ is None

def test_stock_clustering_get_cluster_summary_empty():
    """Test get_cluster_summary with no clusters."""
    clustering = StockClustering()
    summary = clustering.get_cluster_summary()
    assert summary['n_clusters'] == 0
    assert summary['n_noise_points'] == 0
    assert len(summary['cluster_sizes']) == 0

def test_stock_clustering_get_cluster_pairs_empty():
    """Test get_cluster_pairs with no clusters."""
    clustering = StockClustering()
    pairs = clustering.get_cluster_pairs(['A', 'B', 'C'])
    assert isinstance(pairs, list)
    assert len(pairs) == 0

def test_stock_clustering_with_distance_matrix():
    """Test integration between DistanceMetrics and StockClustering."""
    # Create a simple DataFrame with 6 stocks
    # Group A: Stocks 0, 1, 2 are similar
    # Group B: Stocks 3, 4, 5 are similar
    # Groups A and B are different from each other

    # Create artificial distance matrix
    distance_matrix = pd.DataFrame(np.ones((6, 6)),
                                  index=['S0', 'S1', 'S2', 'S3', 'S4', 'S5'],
                                  columns=['S0', 'S1', 'S2', 'S3', 'S4', 'S5'])

    # Set distances within group A to be small
    for i in range(3):
        for j in range(3):
            distance_matrix.iloc[i, j] = 0.2 if i != j else 0

    # Set distances within group B to be small
    for i in range(3, 6):
        for j in range(3, 6):
            distance_matrix.iloc[i, j] = 0.2 if i != j else 0

    # Use small min_cluster_size and high xi to ensure we get clusters
    clustering = StockClustering(min_samples=2, xi=0.01, min_cluster_size=2)
    clustering.fit_predict(distance_matrix)

    # Check that we have clusters
    assert clustering.labels_ is not None

    # Get pairs
    pairs = clustering.get_cluster_pairs(['S0', 'S1', 'S2', 'S3', 'S4', 'S5'])
    assert isinstance(pairs, list)

    # We should have pairs
    summary = clustering.get_cluster_summary()
    assert summary['n_clusters'] > 0

# PairsTradingStrategy Tests
def test_pairs_trading_strategy_init():
    """Test PairsTradingStrategy initialization."""
    strategy = PairsTradingStrategy('AAPL', 'MSFT', z_threshold=2.0, lookback_window=20)
    assert strategy.z_threshold == 2.0
    assert strategy.lookback_window == 20

def test_calculate_spread():
    """Test spread calculation between two price series."""
    # Create two simple price series that are cointegrated
    dates = pd.date_range(start='2020-01-01', periods=30)
    # Use a more controlled example
    price_x = pd.Series(np.arange(1, 31), index=dates)  # Simple linear increase
    price_y = price_x * 2 + 10  # Perfect linear relationship: y = 2x + 10

    strategy = PairsTradingStrategy('X', 'Y', z_threshold=2.0, lookback_window=10)
    spread, beta = strategy.calculate_spread(price_x, price_y)

    # Check results
    assert isinstance(spread, pd.Series)
    assert len(spread) == len(price_x)
    assert isinstance(beta, float)
    assert beta > 0  # Beta should be positive

def test_calculate_zscore():
    """Test z-score calculation with a simple spread series."""
    # Create a simple spread series
    dates = pd.date_range(start='2020-01-01', periods=30)
    spread = pd.Series(np.random.normal(0, 1, 30), index=dates)

    # Calculate z-scores
    strategy = PairsTradingStrategy('AAPL', 'MSFT', z_threshold=2.0, lookback_window=10)
    z_scores = strategy.calculate_zscore(spread)

    # Check z-scores
    assert isinstance(z_scores, pd.Series)
    assert len(z_scores) == len(spread)
    assert pd.isna(z_scores.iloc[:9]).all()  # First 9 values should be NaN due to lookback window

def test_generate_signals():
    """Test signal generation from z-scores."""
    # Create a simple z-score series that crosses thresholds
    dates = pd.date_range(start='2020-01-01', periods=30)
    z_scores = pd.Series(np.zeros(30), index=dates)

    # Set specific values to trigger signals
    z_scores.iloc[5] = 2.5   # Should trigger entry
    z_scores.iloc[6] = 2.5   # Stay in position
    z_scores.iloc[7] = 2.5   # Stay in position
    z_scores.iloc[8] = 0.5   # Cross zero, should trigger exit

    strategy = PairsTradingStrategy('X', 'Y', z_threshold=2.0, lookback_window=10)
    signals = strategy.generate_signals(z_scores)

    # Check signals
    assert isinstance(signals, pd.Series)
    assert len(signals) == len(z_scores)

    # Basic signal check - entry and exit signals exist somewhere
    assert (signals != 0).any(), "No signals were generated"

# PerformanceAnalyzer Tests
def test_performance_analyzer_empty_returns():
    """Test PerformanceAnalyzer with empty returns."""
    empty_returns = pd.Series([])
    metrics = PerformanceAnalyzer.calculate_metrics(empty_returns)
    assert isinstance(metrics, dict)
    assert len(metrics) == 0

def test_performance_analyzer_nan_returns():
    """Test PerformanceAnalyzer with NaN returns."""
    nan_returns = pd.Series([np.nan, np.nan])
    metrics = PerformanceAnalyzer.calculate_metrics(nan_returns)
    assert isinstance(metrics, dict)
    assert len(metrics) == 0
