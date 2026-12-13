import pickle
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from src.logger import logger


# Define project paths
path_lib = Path(__file__).parent.parent
path_models = path_lib / "models"

def model_evaluation(X_test_transform, y_test):
    try:
        logger.info("Model Evaluation Started...")

        # Load trained model
        model_path = path_models / "automl_model.pkl"

        with open(model_path, "rb") as file:
            model = pickle.load(file)

        logger.info("Trained model loaded successfully.")

        # Generate predictions
        y_pred = model.predict(X_test_transform)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        # Classification Report
        report = classification_report(
            y_test,
            y_pred,
            zero_division=0
        )

        # ROC-AUC
        try:
            y_prob = model.predict_proba(X_test_transform)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
        except (AttributeError, ValueError, IndexError) as e:
            roc_auc = None
            logger.warning(f"ROC-AUC could not be calculated: {e}")

        # Display results
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1 Score: {f1:.4f}")
        logger.info(f"Confusion Matrix:\n{cm}")
        logger.info(f"Classification Report:\n{report}")

        if roc_auc is not None:
            logger.info(f"ROC-AUC: {roc_auc:.4f}")

        logger.info("Model Evaluation Completed Successfully.")

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "roc_auc": roc_auc
        }

    except Exception as e:
        logger.exception(f"Model Evaluation Failed: {e}")
        raise
