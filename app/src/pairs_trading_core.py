"""
Core implementation of the ML Pairs Trading strategy.

This module contains classes for distance calculation, stock clustering,
pairs trading strategy implementation, and performance analysis.
"""
# @generated "[partially]" GPT-4o: Generate docstrings and rewrite comments, so that they make sense

from __future__ import annotations
from itertools import combinations
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pingouin # Required
import quantstats as qs
from sklearn.cluster import OPTICS
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform

class DistanceMetrics:
    """
    Static class for calculating various distance metrics between stocks.

    This class provides methods to compute distance matrices between stocks
    using different metrics, which can be used for clustering similar securities.
    """

    @staticmethod
    def euclidean_distance(formation_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate pairwise Euclidean distances between stocks.

        Args:
            formation_data: DataFrame of stock returns with stocks as columns and dates as rows

        Returns:
            DataFrame containing pairwise Euclidean distances between stocks
        """
        # Normalize returns
        scaler = StandardScaler()
        normalized_returns = scaler.fit_transform(formation_data)

        # Calculate pairwise Euclidean distances
        distances = pdist(normalized_returns.T, metric='euclidean')
        distance_matrix = squareform(distances)

        return pd.DataFrame(distance_matrix,
                          index=formation_data.columns,
                          columns=formation_data.columns)

    # @generated "[partially]" GPT-4o: How do I calculate PCA Euclidean distance?
    @staticmethod
    def pca_euclidean_distance(formation_data: pd.DataFrame, n_components: int = 5) -> pd.DataFrame:
        """
        Calculate distances between stocks after PCA dimensionality reduction.

        Args:
            formation_data: DataFrame of stock returns with stocks as columns and dates as rows
            n_components: Number of principal components to use

        Returns:
            DataFrame containing pairwise distances between stocks in PCA space
        """
        # Drop rows with missing data
        clean_data = formation_data.dropna()

        # Standardize across time (each column becomes mean-zero, unit variance)
        scaler = StandardScaler()
        standardized_returns = scaler.fit_transform(clean_data)  # shape: (n_days, n_stocks)

        pca = PCA(n_components=n_components)
        pca_scores = pca.fit_transform(standardized_returns)  # shape: (n_days, n_components)

        # Project each stock onto the top PCs => synthetic return series per stock
        # Use pca.components_ (shape: [n_components, n_stocks]) to rotate each stock
        # Each stock = linear combination of PC scores: take dot product of PC scores with stock's loadings
        synthetic_returns = np.dot(pca_scores, pca.components_)

        # Transpose to get stock-wise synthetic time series
        synthetic_returns = pd.DataFrame(synthetic_returns.T, index=formation_data.columns)

        # Compute Euclidean distance between synthetic return series (each row = a stock)
        dist_matrix = squareform(pdist(synthetic_returns.values, metric='euclidean'))

        return pd.DataFrame(dist_matrix, index=formation_data.columns, columns=formation_data.columns)

    # @generated "[partially]" GPT-4o: How do I use the pcorr from pingouin?
    @staticmethod
    def partial_correlation_distance(formation_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate distance matrix based on partial correlations between stocks.

        Args:
            formation_data: DataFrame of stock returns with stocks as columns and dates as rows

        Returns:
            DataFrame containing distances derived from partial correlations
        """
        # Clean the data first
        clean_data = formation_data.dropna()

        # Calculate partial correlation matrix using pingouin
        pcorr_result = pingouin.pcorr(clean_data)
        # Convert the result to a square matrix with the same order as columns
        corr_matrix = pcorr_result.reindex(index=formation_data.columns, columns=formation_data.columns).fillna(1.0)

        # Convert correlations to distances
        distance_matrix = 1 - np.abs(corr_matrix.values)

        return pd.DataFrame(distance_matrix,
                        index=formation_data.columns,
                        columns=formation_data.columns)


class StockClustering:
    """
    Handles stock clustering using the OPTICS algorithm.

    This class clusters stocks based on their distance matrix and provides
    methods to extract pairs trading candidates from the clusters.
    """

    def __init__(self, min_samples: int = 2, xi: float = 0.05, min_cluster_size: int = 2):
        """
        Initialize the StockClustering object.

        Args:
            min_samples: The number of samples in a neighborhood for a point to be
                         considered a core point (including the point itself)
            xi: Determines the minimum steepness on the reachability plot that
                constitutes a cluster boundary
            min_cluster_size: Minimum number of points to form a cluster
        """
        self.min_samples = min_samples
        self.xi = xi
        self.min_cluster_size = min_cluster_size
        self.clusterer: Optional[OPTICS] = None
        self.labels_: Optional[np.ndarray] = None

    def fit_predict(self, distance_matrix: pd.DataFrame) -> np.ndarray:
        """
        Fit the OPTICS clustering algorithm and predict clusters.

        Args:
            distance_matrix: DataFrame containing pairwise distances between stocks

        Returns:
            Array of cluster labels for each stock
        """
        self.clusterer = OPTICS(
            min_samples=self.min_samples,
            xi=self.xi,
            min_cluster_size=self.min_cluster_size,
            metric='precomputed'
        )

        # Fit and predict clusters
        self.labels_ = self.clusterer.fit_predict(distance_matrix.values)

        return self.labels_

    def get_cluster_pairs(self, stock_symbols: List[str]) -> List[Tuple[str, str]]:
        """
        Get all possible pairs of stocks within each cluster.

        Args:
            stock_symbols: List of stock symbols corresponding to the indices
                          in the distance matrix used for clustering

        Returns:
            List of tuples, each containing a pair of stock symbols from the same cluster
        """
        pairs_list: List[Tuple[str, str]] = []
        if self.labels_ is None:
            return pairs_list

        unique_labels = np.unique(self.labels_)

        for label in unique_labels:
            if label == -1:  # Skip noise points
                continue

            cluster_stocks = [stock_symbols[i] for i, l in enumerate(self.labels_) if l == label]

            # Generate all possible pairs within the cluster
            pairs_list.extend(combinations(cluster_stocks, 2))

        return pairs_list

    # @generated "[partially]" GPT-4o: What useful information can I show for clustering results?
    def get_cluster_summary(self) -> Dict[str, Any]:
        """
        Get a summary of clustering results.

        Returns:
            Dictionary containing cluster statistics including number of clusters,
            number of noise points, and cluster size information
        """
        if self.labels_ is None:
            return {
                'n_clusters': 0,
                'n_noise_points': 0,
                'cluster_sizes': [],
                'avg_cluster_size': 0,
                'max_cluster_size': 0,
                'min_cluster_size': 0
            }

        unique_labels = np.unique(self.labels_)
        n_clusters = len(unique_labels)
        n_noise = list(self.labels_).count(-1)

        cluster_sizes: List[int] = []
        for label in unique_labels:
            if label != -1:
                cluster_size = list(self.labels_).count(label)
                cluster_sizes.append(cluster_size)

        summary: Dict[str, Any] = {
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'cluster_sizes': cluster_sizes,
            'avg_cluster_size': np.mean(cluster_sizes) if cluster_sizes else 0,
            'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
            'min_cluster_size': min(cluster_sizes) if cluster_sizes else 0
        }

        return summary


class PairsTradingStrategy:
    """
    Implements a pairs trading strategy for a given pair of stocks.

    This class handles the spread calculation, z-score generation, signal
    generation, and performance calculation for trading a pair of stocks.
    """

    def __init__(self, x_name: Union[str, Tuple[str]], y_name: Union[str, Tuple[str]],
                 z_threshold: float, lookback_window: int):
        """
        Initialize the pairs trading strategy.

        Args:
            x_name: Name of the first stock in the pair
            y_name: Name of the second stock in the pair
            z_threshold: Z-score threshold for trade entry
            lookback_window: Number of periods to use for z-score calculation
        """
        self.x_name = x_name
        self.y_name = y_name
        self.z_threshold = z_threshold
        self.lookback_window = lookback_window

    def calculate_spread(self, price_x: pd.Series, price_y: pd.Series) -> Tuple[pd.Series, float]:
        """
        Calculate the spread between two price series using linear regression.

        Args:
            price_x: Price series for the first stock
            price_y: Price series for the second stock

        Returns:
            Tuple containing:
                - Spread series (residuals from the linear regression)
                - Beta (hedge ratio) from the regression
        """
        # Ensure we have aligned data
        aligned_data = pd.concat([price_x, price_y], axis=1).dropna()

        # Prepare data for regression: Y ~ X
        X = np.array(aligned_data.iloc[:, 0]).reshape(-1, 1)  # price_x (independent variable)
        y = np.array(aligned_data.iloc[:, 1]).astype(float)   # price_y (dependent variable)

        reg = LinearRegression()
        reg.fit(X, y)

        # Get regression parameters
        beta = reg.coef_[0]      # Hedge ratio (slope coefficient)

        # Calculate spread: Y - beta * X (this gives us the residuals)
        X_flat = aligned_data.iloc[:, 0].values.astype(float)  # price_x as 1D array

        spread = y - beta * X_flat
        spread_series = pd.Series(spread, index=aligned_data.index)

        return spread_series, beta

    def calculate_zscore(self, spread: pd.Series) -> pd.Series:
        """
        Calculate the z-score of the spread using a rolling window.

        Args:
            spread: Series containing spread values

        Returns:
            Series containing z-scores of the spread
        """
        window = self.lookback_window

        rolling_mean = spread.rolling(window=window).mean()
        rolling_std = spread.rolling(window=window).std()

        zscore = (spread - rolling_mean) / rolling_std
        return zscore

    def generate_signals(self, zscore: pd.Series, price_x: Optional[pd.Series] = None,
                         price_y: Optional[pd.Series] = None) -> pd.Series:
        """
        Generate trading signals based on z-scores.

        Args:
            zscore: Series containing z-scores of the spread
            price_x: Price series for the first stock (optional, for checking delisting)
            price_y: Price series for the second stock (optional, for checking delisting)

        Returns:
            Series containing trading signals:
                0 = no position
                1 = enter long y, short x
                -1 = enter short y, long x
                2 = exit position
        """
        signals = pd.Series(0, index=zscore.index)
        position = 0

        for i in range(1, len(zscore)):
            current_zscore = zscore.iloc[i]
            previous_zscore = zscore.iloc[i-1]

            # Check for delisting (NaN prices)
            delisted = False
            if price_x is not None and price_y is not None:
                if (pd.isna(price_x.iloc[i]) if i < len(price_x) else False) or \
                   (pd.isna(price_y.iloc[i]) if i < len(price_y) else False):
                    delisted = True

            # Skip if current z-score is NaN
            if pd.isna(current_zscore):
                continue

            if position == 0:  # No current position - check for entry signals
                if current_zscore < -self.z_threshold:
                    # Z-score drops below -z: Y undervalued relative to X
                    # Strategy: Short X, Long Y (expecting spread to increase)
                    signals.iloc[i] = 1
                    position = 1
                elif current_zscore > self.z_threshold:
                    # Z-score exceeds +z: Y overvalued relative to X
                    # Strategy: Long X, Short Y (expecting spread to decrease)
                    signals.iloc[i] = -1
                    position = -1
                else:
                    signals.iloc[i] = 0

            else:  # Currently in position - check for exit signals
                # Exit condition 1: Stock delisting
                if delisted:
                    signals.iloc[i] = 2
                    position = 0
                # Exit condition 2: Normalized spread reverts and crosses zero
                elif previous_zscore * current_zscore < 0:
                    signals.iloc[i] = 2
                    position = 0

        return signals

    # @generated "[partially]" GPT-4o: How do I decide how much to invest in each stock?
    # @generated "[partially]" GPT-4o: What other metrics can I keep track of?
    def calculate_dollar_performance(self, price_x: pd.Series, price_y: pd.Series,
                                     signals: pd.Series, beta: float,
                                     initial_capital: float = 10000) -> Dict[str, Any]:
        """
        Calculate dollar-based performance of the pairs trading strategy.

        Args:
            price_x: Price series for the first stock
            price_y: Price series for the second stock
            signals: Series containing trading signals
            beta: Hedge ratio from regression
            initial_capital: Initial capital for the strategy

        Returns:
            Dictionary containing performance metrics and time series
        """
        # Align all data
        aligned_data = pd.concat([price_x, price_y, signals], axis=1).dropna()
        aligned_data.columns = ['price_x', 'price_y', 'signals']

        # Initialize tracking variables
        portfolio_value = pd.Series(initial_capital, index=aligned_data.index, dtype=float)
        cash_position = initial_capital
        current_position = 0

        # Position tracking
        shares_x = 0  # Number of shares of stock X
        shares_y = 0  # Number of shares of stock Y
        position_value_x = pd.Series(0.0, index=aligned_data.index, dtype=float)
        position_value_y = pd.Series(0.0, index=aligned_data.index, dtype=float)
        cash_series = pd.Series(cash_position, index=aligned_data.index, dtype=float)

        # Track trades
        trades: List[Dict[str, Any]] = []

        for i in range(1, len(aligned_data)):
            signal = aligned_data['signals'].iloc[i]
            price_x_current = aligned_data['price_x'].iloc[i]
            price_y_current = aligned_data['price_y'].iloc[i]

            # Use current portfolio value for position sizing (compounding effect)
            current_portfolio_value = portfolio_value.iloc[i-1]

            # Handle position changes
            if signal == 1 and current_position == 0:  # Enter long Y, short X
                current_position = 1

                # Calculate position sizes based on current portfolio value
                total_weight = 1 + abs(beta)
                weight_y = 1 / total_weight
                weight_x = -beta / total_weight

                # Dollar amounts for each position (using current portfolio value)
                dollar_amount_y = current_portfolio_value * weight_y  # Long position
                dollar_amount_x = current_portfolio_value * abs(weight_x)  # Short position (absolute value)

                # Calculate shares and round down to whole shares
                shares_y = int(dollar_amount_y / price_y_current)
                shares_x = -int(dollar_amount_x / price_x_current)  # Negative for short

                # Recalculate actual dollar amounts based on whole shares
                actual_dollar_y = shares_y * price_y_current
                actual_dollar_x = abs(shares_x * price_x_current)

                # Update cash: reduce cash by actual long position, increase by actual short proceeds
                cash_position = current_portfolio_value - actual_dollar_y - (shares_x * price_x_current)

                trades.append({
                    'date': aligned_data.index[i],
                    'action': 'ENTER_SHORT_X_LONG_Y',
                    'stock_x': self.x_name,
                    'stock_y': self.y_name,
                    'price_x': price_x_current,
                    'price_y': price_y_current,
                    'shares_x': shares_x,
                    'shares_y': shares_y,
                    'dollar_amount_x': actual_dollar_x,
                    'dollar_amount_y': actual_dollar_y,
                    'portfolio_value_at_entry': current_portfolio_value
                })

            elif signal == -1 and current_position == 0:  # Enter short Y, long X
                current_position = -1

                # Calculate position sizes (reverse of above) based on current portfolio value
                total_weight = 1 + abs(beta)
                weight_y = -1 / total_weight
                weight_x = beta / total_weight

                # Dollar amounts (using current portfolio value)
                dollar_amount_y = current_portfolio_value * abs(weight_y)  # Short position
                dollar_amount_x = current_portfolio_value * weight_x  # Long position

                # Calculate shares and round down to whole shares
                shares_y = -int(dollar_amount_y / price_y_current)  # Negative for short
                shares_x = int(dollar_amount_x / price_x_current)

                # Recalculate actual dollar amounts based on whole shares
                actual_dollar_y = abs(shares_y * price_y_current)
                actual_dollar_x = shares_x * price_x_current

                # Update cash: reduce cash by actual long position, increase by actual short proceeds
                cash_position = current_portfolio_value - actual_dollar_x - (shares_y * price_y_current)

                trades.append({
                    'date': aligned_data.index[i],
                    'action': 'ENTER_LONG_X_SHORT_Y',
                    'stock_x': self.x_name,
                    'stock_y': self.y_name,
                    'price_x': price_x_current,
                    'price_y': price_y_current,
                    'shares_x': shares_x,
                    'shares_y': shares_y,
                    'dollar_amount_x': actual_dollar_x,
                    'dollar_amount_y': actual_dollar_y,
                    'portfolio_value_at_entry': current_portfolio_value
                })

            elif signal == 2 and current_position != 0:  # Exit position
                # Close positions
                exit_value_x = shares_x * price_x_current
                exit_value_y = shares_y * price_y_current

                trades.append({
                    'date': aligned_data.index[i],
                    'action': 'EXIT_POSITION',
                    'stock_x': self.x_name,
                    'stock_y': self.y_name,
                    'price_x': price_x_current,
                    'price_y': price_y_current,
                    'shares_x': shares_x,
                    'shares_y': shares_y,
                    'exit_value_x': exit_value_x,
                    'exit_value_y': exit_value_y,
                    'portfolio_value_before_exit': current_portfolio_value
                })

                # Update cash position: add back all position values
                cash_position += exit_value_x + exit_value_y
                shares_x = 0
                shares_y = 0
                current_position = 0

            # Update position values and portfolio value
            position_value_x.iat[i] = float(shares_x * price_x_current)
            position_value_y.iat[i] = float(shares_y * price_y_current)
            cash_series.iat[i] = float(cash_position)
            portfolio_value.iat[i] = float(cash_position + position_value_x.iat[i] + position_value_y.iat[i])

        # Calculate final performance metrics
        final_value = portfolio_value.iloc[-1]
        total_return_dollars = final_value - initial_capital
        total_return_percent = (final_value / initial_capital) - 1

        # Calculate max/min portfolio values
        max_portfolio_value = portfolio_value.max()
        min_portfolio_value = portfolio_value.min()
        max_drawdown_dollars = max_portfolio_value - min_portfolio_value

        return {
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_return_dollars': total_return_dollars,
            'total_return_percent': total_return_percent,
            'max_portfolio_value': max_portfolio_value,
            'min_portfolio_value': min_portfolio_value,
            'max_drawdown_dollars': max_drawdown_dollars,
            'portfolio_value_series': portfolio_value,
            'position_value_x_series': position_value_x,
            'position_value_y_series': position_value_y,
            'cash_series': cash_series,
            'trades': trades,
            'final_cash': cash_position,
            'final_position_x': position_value_x.iloc[-1],
            'final_position_y': position_value_y.iloc[-1]
        }


class PerformanceAnalyzer:
    """
    Analyzes the performance of trading strategies.

    This class provides static methods to calculate performance metrics
    for trading strategies using quantstats.
    """

    @staticmethod
    def calculate_metrics(returns: pd.Series) -> Dict[str, Any]:
        """
        Calculate a comprehensive set of performance metrics for a returns series.

        Args:
            returns: Series of period returns

        Returns:
            Dictionary containing various performance metrics
        """
        if len(returns) == 0 or returns.isna().all():
            return {}

        # Clean returns
        returns = returns.dropna()

        if len(returns) == 0:
            return {}

        # Basic quantstats metrics
        metrics: Dict[str, Any] = {}

        # Core performance metrics
        metrics['total_return'] = qs.stats.comp(returns)
        metrics['cagr'] = qs.stats.cagr(returns)
        metrics['volatility'] = qs.stats.volatility(returns)
        metrics['sharpe'] = qs.stats.sharpe(returns)
        metrics['sortino'] = qs.stats.sortino(returns)
        metrics['max_drawdown'] = qs.stats.max_drawdown(returns)
        metrics['calmar'] = qs.stats.calmar(returns)

        # Risk metrics
        metrics['var'] = qs.stats.var(returns)
        metrics['cvar'] = qs.stats.cvar(returns)
        metrics['skewness'] = qs.stats.skew(returns)
        metrics['kurtosis'] = qs.stats.kurtosis(returns)

        # Trading metrics
        metrics['win_rate'] = qs.stats.win_rate(returns)
        metrics['profit_factor'] = qs.stats.profit_factor(returns)
        metrics['expected_return'] = qs.stats.expected_return(returns)

        # Drawdown metrics
        drawdown_details = qs.stats.drawdown_details(qs.stats.to_drawdown_series(returns))
        if not drawdown_details.empty:
            metrics['avg_drawdown'] = drawdown_details['max drawdown'].mean()
        else:
            metrics['avg_drawdown'] = 0

        # Additional custom metrics
        metrics['win_loss_ratio'] = qs.stats.win_loss_ratio(returns)

        return metrics
