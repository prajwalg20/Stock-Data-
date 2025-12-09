# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import numpy as np

st.set_page_config(page_title="Stock Price Predictor", layout="centered")
st.title("📊 Stock Price Prediction App")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("combined_stock_data.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    return df

# Create lag + extra features
def create_advanced_features(df, lag=5):
    df = df.copy()
    for i in range(1, lag + 1):
        df[f'Close_lag_{i}'] = df['Close'].shift(i)
        df[f'Volume_lag_{i}'] = df['Volume'].shift(i)
        df[f'Open_lag_{i}'] = df['Open'].shift(i)
    df['MA_3'] = df['Close'].rolling(window=3).mean()
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['Return'] = df['Close'].pct_change()
    df.dropna(inplace=True)
    return df

# Predict function
def predict_stock(df, ticker):
    stock_df = df[df['Ticker'] == ticker].sort_values('Date')
    stock_df = create_advanced_features(stock_df, lag=5)
    feature_cols = [col for col in stock_df.columns if 'lag' in col or 'MA' in col or 'Return' in col]

    X = stock_df[feature_cols]
    y = stock_df['Close']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)

    # Forecast next 5 days
    recent = stock_df.iloc[-5:].copy()
    future_preds = []

    for _ in range(5):
        features = recent[feature_cols].iloc[-1:].values
        pred = model.predict(features)[0]
        future_preds.append(pred)

        new_row = {
            'Close': pred,
            'Open': recent['Open'].iloc[-1],
            'Volume': recent['Volume'].iloc[-1],
        }
        for i in range(1, 6):
            new_row[f'Close_lag_{i}'] = recent['Close'].iloc[-i]
            new_row[f'Volume_lag_{i}'] = recent['Volume'].iloc[-i]
            new_row[f'Open_lag_{i}'] = recent['Open'].iloc[-i]
        new_row['MA_3'] = np.mean(recent['Close'].iloc[-3:])
        new_row['MA_5'] = np.mean(recent['Close'].iloc[-5:])
        new_row['Return'] = (pred - recent['Close'].iloc[-1]) / recent['Close'].iloc[-1]

        recent = pd.concat([recent, pd.DataFrame([new_row])], ignore_index=True)

    forecast_df = pd.DataFrame({
        'Day': [f'Day {i+1}' for i in range(5)],
        'Forecasted Close Price': future_preds
    })

    # Combine for download
    results_df = pd.DataFrame({
        'Actual Close': y_test.values,
        'Predicted Close': preds
    }).reset_index(drop=True)

    return y_test, preds, rmse, mae, forecast_df, results_df

# UI
df = load_data()
tickers = df['Ticker'].unique()
selected_ticker = st.selectbox("Select a stock to predict:", tickers)

if st.button("Predict"):
    with st.spinner("Training model and predicting..."):
        y_test, preds, rmse, mae, forecast_df, results_df = predict_stock(df, selected_ticker)

        # Plot
        st.subheader(f"📈 {selected_ticker} - Actual vs Predicted Close Prices")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_test.values, label="Actual Price", linewidth=2)
        ax.plot(preds, label="Predicted Price", linestyle='--')
        ax.set_xlabel("Time (Recent Days)")
        ax.set_ylabel("Close Price")
        ax.set_title(f"{selected_ticker} Stock Price Prediction")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # Metrics
        st.subheader("📊 Model Evaluation Metrics")
        st.metric("RMSE", f"{rmse:.2f}")
        st.metric("MAE", f"{mae:.2f}")

        # Forecast table
        st.subheader("🔮 Forecast for Next 5 Days")
        st.dataframe(forecast_df)

        # Download CSV
        st.subheader("📥 Download Prediction Results")
        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Actual vs Predicted CSV",
            data=csv,
            file_name=f'{selected_ticker}_prediction_results.csv',
            mime='text/csv',
        )
