from sklearn.metrics import classification_report
from src.logger import logger


def model_evaluate(y_test, y_pred):
    try:
        logger.info(f"Model Evaluation Started......")
        report = classification_report(y_test, y_pred)

        logger.info(f"Classification report :\n{report}")
        logger.info(f"Model Evaluation Completed Successfully....")
        return report
    
    except Exception as e:
        logger.exception(f"Error in model_evaluation : {e}")
    raise
