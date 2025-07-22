from fastapi import FastAPI, File, UploadFile, HTTPException    # FastAPI tools for building the desktop API
from fastapi.middleware.cors import CORSMiddleware  # Middleware to allow cross origin requests for frontend access
from pydantic import BaseModel  # Used for data validation and structured inputs
from train_model import train_model
import pandas as pd
import joblib   # For loading the trained model
import os
import logging
import sys

# File paths for dataset and models
UPLOAD_PATH = "uploaded_data.csv"
MODEL_PATH = "model.pkl"

# Configure logging to output to both a file and the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("server.log", mode='a'),
        logging.StreamHandler(sys.stdout)
    ]
)

# Redirect print statements to logger
class StreamToLogger:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level
    def write(self, message):
        if message.strip():
            self.logger.log(self.level, message.strip())
    def flush(self):
        pass

# Apply logging redirection
sys.stdout = StreamToLogger(logging.getLogger(), logging.INFO)
sys.stderr = StreamToLogger(logging.getLogger(), logging.ERROR)


# Initialise FastAPI app
app = FastAPI()

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the structure of expected inputs for prediction
class PredictInput(BaseModel):
    date: str
    rainfall: float
    temp_anomaly: float

# Endpoint to upload CSV file and retrain the model
@app.post("/upload_csv")
async def upload_csv(file: UploadFile = File(...)):
    try:
        logging.info("Received CSV file for upload.")
        contents = await file.read()

        # Overwrite existing file
        if os.path.exists(UPLOAD_PATH):
            os.remove(UPLOAD_PATH)  # Removes old file if it exists

        with open(UPLOAD_PATH, "wb") as f:
            f.write(contents)   # Saves the new file

        logging.info(f"Saved file to {UPLOAD_PATH}. Beginning training...")
        train_model(UPLOAD_PATH, MODEL_PATH)

        logging.info("Model trained and saved successfully.")
        return {"message": "Dataset uploaded and model trained successfully."}
    except Exception as e:
        logging.error(f"Upload/Training Failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload/Training Failed: {str(e)}")

# Endpoint to generate a price prediction
@app.post("/predict")
async def predict_price(input: PredictInput):
    try:
        logging.info(f"Received prediction request: {input}")
        
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(status_code=400, detail="Model not trained yet.")

        # Load the trained model
        model = joblib.load(MODEL_PATH)
        logging.info("Model loaded.")

        # Load dataset to extract lags
        df = pd.read_csv(UPLOAD_PATH, parse_dates=["date"])
        logging.info(f"DataFrame loaded with {len(df)} rows")

        # Creates a 3 period lag
        n_lags = 3
        for lag in range(1, n_lags + 1):
            df[f"lag_{lag}"] = df["spot_price"].shift(lag)
        df = df.dropna()

        # Get most recent lag values
        latest_lags = df.iloc[-1:][[f"lag_{i}" for i in range(1, n_lags + 1)]].values.flatten().tolist()

        # Create input vector: [rainfall, temp_anomaly, lag_1, lag_2, lag_3]
        input_data = [input.rainfall, input.temp_anomaly] + latest_lags
        logging.info(f"Final input vector: {input_data}")

        predicted_price = model.predict([input_data])[0]
        logging.info(f"Predicted price: {predicted_price}")
        return {"predicted_price": predicted_price}

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")