import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

import datetime

# List of stock tickers
TICKERS = ['AMZN', 'NFLX', 'AMD', 'GME', 'TSLA']

# Download historical data (last 10+ years)
end_date = datetime.datetime.today()
start_date = end_date - datetime.timedelta(days=365*12)  # 12 years for buffer

stock_data = {}
for ticker in TICKERS:
    data = yf.download(ticker, start=start_date, end=end_date)
    stock_data[ticker] = data['Close'].dropna()

# LSTM parameters
LOOKBACK = 60  # days
FUTURE_DAYS = 2520  # ~10 years of trading days (252 days/year)
EPOCHS = 20
BATCH_SIZE = 32

for ticker in TICKERS:
    print(f'\nProcessing {ticker}...')
    prices = stock_data[ticker].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices)

    # Prepare training data
    X, y = [], []
    for i in range(LOOKBACK, len(scaled_prices)):
        X.append(scaled_prices[i-LOOKBACK:i, 0])
        y.append(scaled_prices[i, 0])
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    # Build LSTM model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train model
    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    # Predict next 10 years
    last_sequence = scaled_prices[-LOOKBACK:]
    future_predictions = []
    current_sequence = last_sequence.copy()
    for _ in range(FUTURE_DAYS):
        pred = model.predict(current_sequence.reshape(1, LOOKBACK, 1), verbose=0)
        future_predictions.append(pred[0, 0])
        current_sequence = np.append(current_sequence[1:], pred, axis=0)

    # Inverse transform predictions
    future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1)).flatten()

    # Plot
    plt.figure(figsize=(14, 6))
    plt.plot(stock_data[ticker].index, prices.flatten(), label='Historical')
    future_dates = pd.date_range(stock_data[ticker].index[-1], periods=FUTURE_DAYS+1, freq='B')[1:]
    plt.plot(future_dates, future_predictions, label='Predicted (Next 10 Years)')
    plt.title(f'{ticker} Stock Price Prediction (10 Years)')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.tight_layout()
    plt.show() 