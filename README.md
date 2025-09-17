# 📈 Stock Price Prediction

This project is a quantitative analysis and machine learning approach to predict the daily price movement of a publicly traded stockstock. It uses historical stock data to engineer predictive features and trains a classification model to forecast whether the stock price will go up or down.

The core logic is demonstrated in the `predict_stock.ipynb` notebook.

## 📜 Project Overview

The goal of this project is to build and backtest a simple trading strategy. The process involves:

1.  **Data Acquisition**: Fetching historical daily stock data.
2.  **Feature Engineering**: Creating new predictors from the base data (Price, Volume, etc.) to capture market trends and momentum.
3.  **Model Training**: Using a machine learning model (e.g., `RandomForestClassifier`) to learn patterns from the engineered features.
4.  **Backtesting**: Simulating the trading strategy on historical data to evaluate its performance, while carefully avoiding lookahead bias.

---

## 🛠️ Methodology

The predictive power of the model relies heavily on the quality of the features provided to it. This project focuses on creating two key types of features across multiple time horizons.

### Feature Engineering

The script generates features for several time windows (horizons), such as 2, 5, 60, and 250 days, which correspond to short-term, weekly, quarterly, and yearly trends.

For each horizon, two features are created:

1.  **`Close Ratio` (Price vs. Moving Average)**
    -   **Calculation**: `Current Close Price / Rolling Average Close Price`
    -   **Purpose**: This feature measures how the current price deviates from its recent historical average. A value greater than 1 suggests the stock is trading above its recent trend (potentially overbought), while a value less than 1 suggests it's trading below (potentially oversold).

    ```python
    # Example for a single horizon
    rolling_averages = stock_data.rolling(horizon).mean()
    stock_data[f"Close Ratio_{horizon}"] = stock_data["Close"] / rolling_averages["Close"]
    ```

2.  **`Trend` (Recent Performance)**
    -   **Calculation**: The sum of "up" days over the last `horizon` days. This is calculated on data shifted by one day to ensure we only use past information.
    -   **Purpose**: This feature captures the market's momentum. A high value indicates that the stock has had a strong positive trend recently, which might influence future price movements. The use of `.shift(1)` is critical to prevent the model from "cheating" by using information from the day it's trying to predict.

    ```python
    # Example for a single horizon
    stock_data[f"Trend_{horizon}"] = stock_data.shift(1).rolling(horizon).sum()["Target"]
    ```

### Backtesting

The model is trained and evaluated sequentially over time. This simulates how a real trading algorithm would operate: making predictions for a future period based only on data from the past. This approach provides a more realistic estimate of the strategy's potential performance.

---

## 🚀 Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

-   Python 3.8+
-   Jupyter Notebook or JupyterLab

### Installation

1.  **Clone the repository:**
    ```sh
    git clone <your-repository-url>
    cd predict_stock_random_forest_model
    ```

2.  **Install the required libraries:**
    It's recommended to use a virtual environment.
    ```sh
    # Create and activate a virtual environment (optional but recommended)
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

    # Install dependencies
    pip install pandas scikit-learn yfinance matplotlib jupyterlab
    ```

### Usage

1.  **Launch JupyterLab:**
    ```sh
    jupyter lab
    ```

2.  **Run the Notebook:**
    Open the `predict_stock.ipynb` notebook and run the cells sequentially to see the data processing, model training, and backtesting in action.

---

## ⚙️ Technologies Used

-   **Python**: Core programming language.
-   **Pandas**: For data manipulation and analysis.
-   **Scikit-learn**: For building and evaluating the machine learning model.
-   **yfinance**: To download historical stock market data.
-   **Matplotlib**: For data visualization.
-   **JupyterLab**: As the interactive development environment.

---

## ⚠️ Disclaimer

This project is for educational and demonstrational purposes only. It does not constitute financial, investment, or trading advice. The stock market is inherently risky, and past performance is not indicative of future results. Do not risk money that you cannot afford to lose.

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.