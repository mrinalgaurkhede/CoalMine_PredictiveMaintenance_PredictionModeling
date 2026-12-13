import pickle
from pathlib import Path
import pandas as pd
from src.logger import logger

# Define project paths
path_lib = Path(__file__).parent.parent
path_models = path_lib / "models"

# Features used during model training
feature_columns = [
    "vibration_rms",
    "vibration_peak",
    "vibration_kurtosis",
    "vibration_crest_factor",
    "bpfo_amplitude",
    "bpfi_amplitude",
    "bsf_amplitude",
    "ftf_amplitude",
    "bearing_temperature",
    "acoustic_level",
    "rotational_speed",
    "ambient_temperature",
    "humidity",
    "dust_concentration",
    "moisture_level",
    "operating_hours",
    "conveyor_load",
    "belt_speed",
    "motor_current",
    "lubrication_age_hours",
    "last_maintenance_hours",
    "previous_failure_count",
    "seal_condition_score",
    "bearing_age_months"
]


def model_prediction(input_data):
    try:
        logger.info("Model Prediction Started...")

        # Validate input
        if not isinstance(input_data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing_columns = [
            col for col in feature_columns
            if col not in input_data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        # Arrange features in training order
        input_data = input_data[feature_columns]

        # Load preprocessing transformer
        transformer_path = path_models / "transformer.pkl"

        with open(transformer_path, "rb") as file:
            transformer = pickle.load(file)

        # Load trained ML model
        model_path = path_models / "automl_model.pkl"

        with open(model_path, "rb") as file:
            model = pickle.load(file)

        logger.info("Transformer and model loaded successfully.")

        # Transform incoming data
        transformed_data = transformer.transform(input_data)

        # Generate predictions
        predictions = model.predict(transformed_data)

        logger.info("Predictions generated successfully.")

        return predictions.tolist()

    except Exception as e:
        logger.exception(f"Model Prediction Failed: {e}")
        raise
