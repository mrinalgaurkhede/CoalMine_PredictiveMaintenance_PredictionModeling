
import pandas as pd

from fastapi import FastAPI, HTTPException

from app.schema import CoalMineInput, PredictionResponse
from src.model_prediction import model_prediction
from src.logger import logger


# Initialize FastAPI application
app = FastAPI(
    title="Coal Mine Predictive Maintenance API",
    description="Predict bearing failure within the next 7 days.",
    version="1.0.0"
)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Coal Mine Predictive Maintenance API is running!"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict_failure(input_data: CoalMineInput):

    try:
        logger.info("Prediction API Called")

        # Convert input into DataFrame
        input_df = pd.DataFrame([input_data.model_dump()])

        # Generate prediction
        prediction = model_prediction(input_df)

        # Extract predicted class
        result = int(prediction[0])

        # Prepare prediction message
        if result == 1:
            message = "Failure predicted within 7 days."
        else:
            message = "No failure predicted within 7 days."

        logger.info(f"Prediction Result: {result}")

        return PredictionResponse(
            prediction=result,
            result=message
        )

    except Exception as e:

        logger.exception(f"Prediction API Error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check application logs."
        )
