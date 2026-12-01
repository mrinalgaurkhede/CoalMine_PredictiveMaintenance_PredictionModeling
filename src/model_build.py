from flaml import AutoML
from pathlib import Path 
from src.logger import logger

# Define path_lib 
path_lib = Path(__file__).parent.parent

# Define path_root
path_root = path_lib/"logs"

def model_build(X_train_resample,y_train_resample):
    try:
      automl = AutoML()

      automl_settings = {
         "time_budget": 60, # In seconds
         "metric": 'accuracy', # Primary metrics for hyperparameter
         "task": 'classification', # Task Type
         "log_file_name": path_root/'flaml.log', # flaml log file
      }

      automl.fit(X_train_resample,y_train_resample,
                            **automl_settings) # Seen Data

      return automl
      
    except Exception as e:
       logger.exception(f'Error in model_build : {e}')
    raise 