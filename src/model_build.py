from flaml import AutoML
from src.logger import logger
from pathlib import Path
import pickle 


# Define path_lib :To acess each and every file/ To get absolute path of the project directory.
path_lib = Path(__file__).parent.parent

# Define path for logs and models:To get absolute path of the logs/models directory.
path_logs = path_lib/"logs"
path_models = path_lib/"models"

# If folders does not exist then create them.
path_logs.mkdir(parents = True, exist_ok = True)
path_models.mkdir(parents = True, exist_ok = True)

def model_build(X_train_resample, y_train_resample):
   try:
      #Define Automation model using flaml Library
      automl = AutoML()

      automl_settings = {
         "time_budget": 60, # in seconds
         "metric": 'accuracy',
         "task": 'classification',
         "log_file_name": path_logs/"flaml.log",
        }
         
      automl.fit(X_train_resample, 
                  y_train_resample,
                  **automl_settings)

      # Saving pickle file of the model
      model_path = path_models/"automl_model.pkl"

      # Process of Serialization of the model using pickle library
      with open(model_path, "wb") as f:
            pickle.dump(automl, f)

      return automl

   except Exception as e:
        logger.exception(f"Exception occured in model_build function: {e}")
   raise
