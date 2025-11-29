# Pairs Trading with Clustering

A Streamlit application for visualizing and implementing pairs trading strategies using unsupervised machine learning methods.

Based on: [Machine Learning for Pairs Trading: a Clustering-based Approach](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5080998)

## Features

- Interactive data visualization for stock pairs
- Clustering-based pair selection using UMAP and other algorithms
- Distance analysis between potential trading pairs
- Backtesting and strategy performance metrics

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv sync
```

### Alternative: pip installation

```bash
pip install -r requirements.txt
```

## How to Start

Run the application using:

```bash
uv run streamlit run app/src/app.py
```

Or with pip installation:

```bash
streamlit run app/src/app.py
```

The app will launch in your default web browser automatically.

## Running Tests

Execute tests from the command line using:

```bash
uv run pytest app/tests.py
```

Or with pip installation:

```bash
pytest app/tests.py
```

## Project Structure

```
├── app/
│   ├── src/
│   │   ├── app.py              # Main Streamlit application
│   │   ├── data_loader.py      # Data loading utilities
│   │   ├── data_manager.py     # Data management
│   │   ├── pairs_trading_core.py # Core trading logic
│   │   └── views/              # UI components
│   │       ├── clustering_results.py
│   │       ├── data_overview.py
│   │       ├── distance_analysis.py
│   │       └── trading_strategy.py
│   └── tests.py                # Test suite
├── pyproject.toml              # Project configuration
├── requirements.txt            # Legacy pip dependencies
└── README.md
```

## License

MIT License
