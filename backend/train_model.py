import pandas as pd
import joblib
import logging
from sklearn.ensemble import RandomForestRegressor  # ML model used in this example
from sklearn.model_selection import train_test_split    # For data splitting
from sklearn.metrics import mean_squared_error  # Needed to evaluate performance

MODEL_PATH = "model.pkl"

# Reset log file at the beginning of training
with open("server.log", "w", encoding="utf-8") as f:
    f.write("")

# Train the model based on CSV data
def train_model(csv_path: str, model_path: str = MODEL_PATH, n_lags: int = 3):
    try:
        logging.info("[TRAIN] Loading dataset...")
        # Load data assuming ISO format (yyyy-MM-dd)
        df = pd.read_csv(csv_path, parse_dates=["date"])

        # Sort by date to ensure correct lagging
        df = df.sort_values("date")

        # Validate the required columns
        required_cols = ["date", "rainfall", "temp_anomaly", "spot_price"]
        if not all(col in df.columns for col in required_cols):
            missing = [col for col in required_cols if col not in df.columns]
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        # Remove existing lag columns if they exist
        df = df[[col for col in df.columns if not col.startswith("lag_")]]
        
        # Create lag features
        logging.info("[TRAIN] Creating lag features...")
        for lag in range(1, n_lags + 1):
            df[f"lag_{lag}"] = df["spot_price"].shift(lag)

        # Drop rows with NaNs caused by lagging if they exist
        df = df.dropna()

        # Define features and target
        feature_cols = ["rainfall", "temp_anomaly"] + [f"lag_{i}" for i in range(1, n_lags + 1)]
        X = df[feature_cols]
        y = df["spot_price"]

        # Split into training/testing for evaluation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the model using random forest regression        
        logging.info("[TRAIN] Training model...")
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Used for model evaluation
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        logging.info(f"[TRAIN] Model trained. Test MSE: {mse:.2f}")

        # Save trained model to model.pkl file
        logging.info("[TRAIN] Saving model...")
        joblib.dump(model, model_path)
        logging.info(f"[TRAIN] Model saved to: {model_path}")

    except Exception as e:
        logging.error(f"[TRAIN ERROR] {e}")
        raise