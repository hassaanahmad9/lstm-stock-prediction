# Stock Price Prediction with PyTorch LSTMs — and Why It's Harder Than It Looks

An LSTM-based time series model that predicts next-day stock closing prices from
historical price/volume data and technical indicators, evaluated with **walk-forward
validation** against a **naive persistence baseline**.

## Why this project exists

Most "LSTM stock predictor" tutorials show an impressive-looking chart and stop there.
This project goes one step further and asks the question that actually matters:
**does the model beat the dumbest possible forecast "tomorrow's price = today's
price"?** The answer, reported honestly in the results below, is usually "not by
much, if at all" and that negative result is the actual point of the project.

This is a demonstration of:
- Building and training a multivariate LSTM in PyTorch
- Correct time-series methodology (no shuffling, no data leakage between train/test)
- Walk-forward validation instead of a single lucky train/test split
- Comparing against a real baseline instead of only reporting the model's own metrics
- Being explicit about what the results do and don't show

## Method

1. **Data**: daily OHLCV data pulled via `yfinance` for a configurable ticker.
2. **Features**: closing price, volume, daily return, 10-day and 30-day simple
   moving averages, and 14-day RSI.
3. **Model**: a 2-layer LSTM (32 hidden units, dropout 0.2) followed by a linear
   output layer, predicting the next day's closing price from the prior 29 days
   of features.
4. **Baseline**: naive persistence forecast (predict tomorrow = today).
5. **Validation**: walk-forward validation across 5 sequential folds. Each fold's
   scaler is fit only on that fold's training data to prevent look-ahead bias, and
   the model is retrained from scratch on each fold's training window.
6. **Metric**: RMSE in price units (dollars), comparing LSTM vs. naive baseline
   per fold.

## Results


| Fold | LSTM RMSE | Naive RMSE | LSTM beats naive? |
|------|-----------|------------|--------------------|
| 1    | 3.993502	 |3.139705	  |False               |
| 2    | 7.563479	 |2.150282	  |False               |
| 3    | 16.35375	 |2.918360    |False               |
| 4    | 8.835793	 |4.470319	  |False               |
| 5    | 28.062645 |4.530316	  |False               |

## Running it

```bash
pip install -r requirements.txt
jupyter lab stock_lstm_advanced.ipynb
```

Run the cells top to bottom. Change `ticker` in the "Download data" cell to try a
different stock, and `n_folds` / `initial_train_frac` in the walk-forward cell to
change the validation setup.

## Possible extensions

- Multi-day-ahead forecasting instead of single-step
- Comparing against additional baselines (e.g. ARIMA, linear regression on the
  same features)
- Testing across multiple tickers / sectors to see if results are consistent
- Volatility regime analysis: does the model do better in trending vs. choppy markets?
