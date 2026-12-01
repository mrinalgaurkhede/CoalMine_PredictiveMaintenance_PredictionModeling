from src.logger import logger

def model_predict(automl, X_test_transform):
    try:
        logger.info(f"Model Prediction Started......")
        y_pred = automl.predict(X_test_transform) # Unseen Data

        logger.info(f"Model Prediction Completed Successfully....")
        return y_pred
    
    except Exception as e:
        logger.exception(f"Error in model_predict : {e}")
    raise
