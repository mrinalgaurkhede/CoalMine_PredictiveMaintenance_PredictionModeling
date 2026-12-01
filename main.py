from src import model_evaluation
from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_build import model_build
from src.model_prediction import model_predict
from src.model_evaluation import model_evaluate


def main():

    #Step1 : Data Ingestion
    df = data_ingestion()

    # Step2 : Data Preprocessing
    X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)

    # Step3 : Model Building
    automl = model_build(X_train_resample,y_train_resample)

    # Step4 : Model Prediction
    y_pred = model_predict(automl, X_test_transform)

    #Step5 : Model Evaluation
    report = model_evaluate(y_test , y_pred)
    
main()
