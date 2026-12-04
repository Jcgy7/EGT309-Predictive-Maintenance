# EGT309 - Predictive Maintenance

## Project Overview

This project aims to develop an end-to-end machine learning pipeline to predict whether a machine requires maintenance using sensor readings and derived machine data.

The objective is to identify maintenance requirements and support decisions that reduce unexpected machine failures and production downtime.

## Group Information

Group Name: Cereal Prawn

| Member      | GitHub   | Responsibility                     |
| ----------- | -------- | ---------------------------------- |
| Javier      | Jcgy7    | Task 1 - EDA and Data Cleaning     |
| Pandurangan | dyrrouth | Task 2 - Machine Learning Pipeline |

### File Contributions

| File                                 | Contributor |
| ------------------------------------ | ----------- |
| `eda.ipynb`                          | Javier      |
| `src/data_cleaning.py`               | Javier      |
| `src/cleaning_config.json`           | Javier      |
| `tests/test_data_cleaning.py`        | Javier      |
| `tests/test_pipeline_integration.py` | Javier      |
| `src/data_loader.py`                 | Pandurangan |
| `src/data_split.py`                  | Pandurangan |
| `src/feature_engineering.py`         | Pandurangan |
| `src/train.py`                       | Pandurangan |
| `src/evaluate.py`                    | Pandurangan |
| `src/model_comparison.py`            | Pandurangan |
| `src/model_tuning.py`                | Pandurangan |
| `src/threshold_tuning.py`            | Pandurangan |
| `src/feature_importance.py`          | Pandurangan |
| `src/feature_audit.py`               | Pandurangan |
| `src/final_model.py`                 | Pandurangan |
| `src/main.py`                        | Pandurangan |
| `src/config.json`                    | Pandurangan |
| `src/tuning_config.json`             | Pandurangan |
| `src/final_model_config.json`        | Pandurangan |
| `tests/test_model_pipeline.py`       | Pandurangan |
| `run.sh`                             | Pandurangan |
| `README.md`                          | Both        |

## Dataset

The dataset contains 100,000 readings from 50 machines with 13 columns.

The target variable is `maintenance_required`:

- 0: Maintenance not required
- 1: Maintenance required

The original dataset should be placed at:

`data/proj_machine_readings.csv`

The dataset is not included in the public GitHub repository.

## Exploratory Data Analysis

The EDA is documented in `eda.ipynb`.

The main findings were:

- 14,000 temperature readings are missing, accounting for 14% of the dataset.
- 6,703 vibration readings contain negative values.
- Most negative vibration readings occur at every 15th row, suggesting a systematic sign error.
- No duplicate observations were identified.
- Approximately 19.7% of observations require maintenance.
- Temperature and vibration outliers have higher maintenance requirement rates.
- Anomaly flag and downtime risk are highly correlated.
- Higher temperature, higher vibration and lower predicted remaining life are associated with maintenance requirements.

These findings were used to decide how the data should be cleaned and which features should be investigated during model development.

## Data Cleaning

Data cleaning is implemented in `src/data_cleaning.py` using the DataCleaner class.

| Issue               | Method              | Justification                            |
| ------------------- | ------------------- | ---------------------------------------- |
| Missing temperature | Mean imputation     | Approximately symmetrical distribution   |
| Negative vibration  | Absolute value      | Preserve vibration magnitude             |
| Sensor outliers     | Retain              | May indicate abnormal machine conditions |
| Duplicate rows      | No removal required | No duplicates detected                   |
| Timestamp           | Datetime conversion | Supports chronological splitting         |

The temperature imputation value is calculated using training data only and is then applied to the validation and testing data. This prevents information from the validation and testing sets from influencing the cleaning process.

Cleaning settings can be changed in `src/cleaning_config.json`. Both mean and median imputation are supported, and vibration correction can be enabled or disabled.

The original dataset is not modified.

## Machine Learning Pipeline

The machine learning pipeline is implemented using Python scripts in the `src` folder.

The pipeline consists of the following stages:

1. Import the dataset into SQLite and retrieve the readings.
2. Validate the dataset and configured input features.
3. Split the data chronologically.
4. Perform data cleaning and optional feature engineering.
5. Train the classification models.
6. Evaluate and compare model performance.
7. Retrain and save the selected model.

### Data Splitting

| Dataset    | Number of readings |
| ---------- | -----------------: |
| Training   |             64,000 |
| Validation |             16,000 |
| Testing    |             20,000 |

The data is sorted by timestamp before splitting instead of being randomly shuffled. This allows the models to train on earlier readings and be evaluated on more recent readings.

The validation set is used for model comparison and parameter selection. Once a model is selected, the training and validation sets are combined to retrain it using 80,000 readings.

### Feature Selection

We initially trained the models using five sensor features before investigating additional features.

| Feature                  | Used in final model | Reason                                 |
| ------------------------ | ------------------- | -------------------------------------- |
| Temperature              | Yes                 | Thermal condition                      |
| Vibration                | Yes                 | Mechanical condition                   |
| Humidity                 | Yes                 | Environmental condition                |
| Pressure                 | Yes                 | Operating condition                    |
| Energy consumption       | Yes                 | Power usage                            |
| Predicted remaining life | Yes                 | Estimated remaining machine lifespan   |
| Machine status           | No                  | May reveal an existing failure         |
| Anomaly flag             | No                  | Directly related to maintenance labels |
| Downtime risk            | No                  | Redundant with anomaly flag            |
| Failure type             | No                  | May reveal an existing diagnosis       |
| Machine ID               | No                  | Machine identifier                     |
| Timestamp                | Sorting only        | Chronological data splitting           |

Predicted remaining life is included on the assumption that the estimate is available before making a maintenance decision.

### Feature Engineering

Three additional features were created in `src/feature_engineering.py`.

| Feature                           | Reason                                                      |
| --------------------------------- | ----------------------------------------------------------- |
| Temperature deviation             | Measures how far temperature is from its typical value      |
| Vibration squared                 | Represents nonlinear changes in vibration intensity         |
| Temperature-vibration interaction | Represents combined temperature and vibration abnormalities |

The reference temperature is calculated from the median temperature of the training data.

Feature engineering improved Logistic Regression significantly, but produced little improvement for Random Forest and Gradient Boosting. It was therefore kept as an optional pipeline setting.

Changes in temperature and vibration between previous machine readings were also investigated, but were not retained as they did not improve validation performance.

## Machine Learning Models

Three classification models were trained and compared.

### Logistic Regression

Logistic Regression was selected as a simple and interpretable baseline for binary classification.

StandardScaler is applied to the input features because differences in feature scales can affect the model.

### Random Forest

Random Forest combines multiple decision trees to produce predictions. It was selected because it can capture nonlinear relationships between sensor readings and maintenance requirements.

### Gradient Boosting

Gradient Boosting builds decision trees sequentially, with each stage attempting to correct errors made by previous stages.

It was selected to investigate whether sequential learning could improve classification performance compared to Random Forest.

## Model Optimisation

Several experiments were conducted to compare different methods of improving model performance.

### Class Balancing

Since only around 19.7% of the dataset requires maintenance, balanced sample weights were tested to give greater importance to minority class observations.

This improved Logistic Regression recall but did not consistently improve the F1 scores of the tree-based models.

### Hyperparameter Tuning

GridSearchCV was used to investigate different model parameters.

TimeSeriesSplit was used with three chronological cross-validation splits to preserve the order of the data.

The parameters investigated included:

- Logistic Regression: regularisation strength (C).
- Random Forest: maximum depth and minimum samples per leaf, using 100 trees.
- Gradient Boosting: number of trees, learning rate and maximum depth.

F1 score was used to select the best parameter combination.

### Threshold Optimisation

Classification thresholds between 0.01 and 0.99 were evaluated instead of relying only on the default threshold of 0.5.

This allowed us to investigate the trade-off between detecting maintenance cases and generating unnecessary maintenance alerts.

Thresholds were selected using validation F1 scores.

## Model Evaluation

The following metrics were used:

| Metric            | Purpose                                           |
| ----------------- | ------------------------------------------------- |
| Accuracy          | Overall proportion of correct predictions         |
| Balanced accuracy | Accounts for differences in class distribution    |
| Precision         | Proportion of maintenance alerts that are correct |
| Recall            | Proportion of actual maintenance cases detected   |
| F1 score          | Balance between precision and recall              |

Accuracy alone is not sufficient because the dataset contains considerably more non-maintenance cases.

Recall is important because missed maintenance cases may result in machine failures. Precision is also important because unnecessary maintenance alerts may waste resources and cause downtime.

F1 score was used as the main model selection metric to account for both considerations.

Confusion matrices are generated to provide a more detailed comparison of correct and incorrect predictions.

### Experimental Results

The table below shows the validation F1 scores obtained during the sensor-based experiments.

| Experiment                        | Logistic Regression | Random Forest | Gradient Boosting |
| --------------------------------- | ------------------: | ------------: | ----------------: |
| Baseline                          |              21.82% |        58.01% |            58.00% |
| Class balancing                   |              39.63% |        57.02% |            57.84% |
| Feature engineering               |              45.64% |        57.92% |            57.98% |
| Combined                          |              43.60% |        56.63% |            57.88% |
| Hyperparameter tuning             |              45.71% |        57.99% |            57.99% |
| Tuning and threshold optimisation |              51.89% |        57.99% |            58.05% |

The best sensor-only configuration was Random Forest with a classification threshold of 0.44, achieving a validation F1 score of 58.15%.

We then investigated whether additional machine data could improve performance.

| Feature configuration            | Best model                        | Validation accuracy | Validation F1 |
| -------------------------------- | --------------------------------- | ------------------: | ------------: |
| Five sensor features             | Random Forest                     |              88.17% |        58.15% |
| Sensors and remaining life       | Gradient Boosting                 |              90.46% |        70.11% |
| Sensors and operational features | Random Forest / Gradient Boosting |                100% |          100% |

The perfect results obtained using operational features were investigated further.

We found that the maintenance labels could be reproduced by checking whether any of the following conditions were true:

- Predicted remaining life is below 20.
- Machine status is equal to 2.
- Anomaly flag is equal to 1.

This rule matched all 80,000 training and validation labels. Including all three features would therefore allow the model to reproduce the existing maintenance decision rule.

We decided not to use this feature combination as the final model. Predicted remaining life was retained as a useful but conditional input, while machine status and anomaly flag were excluded.

### Feature Importance

Permutation feature importance was performed on the sensor-only Random Forest model using validation data.

| Feature            | Mean decrease in F1 score |
| ------------------ | ------------------------: |
| Temperature        |                  0.335800 |
| Vibration          |                  0.139560 |
| Pressure           |                  0.003283 |
| Energy consumption |                  0.002940 |
| Humidity           |                  0.002723 |

Temperature and vibration had the largest influence on the model's predictions, which supports the findings from our EDA.

## Final Model

Gradient Boosting was selected using the five sensor features and predicted remaining life.

The selected configuration is:

- Number of trees: 100
- Learning rate: 0.1
- Maximum depth: 3
- Classification threshold: 0.26
- Random state: 42
- Class balancing: Disabled
- Additional engineered features: Disabled

This configuration was selected based on its higher validation F1 score and recall compared to the sensor-only models.

### Final Test Results

| Metric            | Sensor-only Random Forest | Selected Gradient Boosting |
| ----------------- | ------------------------: | -------------------------: |
| Accuracy          |                    88.04% |                     90.42% |
| Balanced accuracy |                    70.21% |                     77.22% |
| Precision         |                    98.36% |                     94.22% |
| Recall            |                    40.59% |                     55.29% |
| F1 score          |                    57.47% |                     69.68% |

The selected model achieved better recall and F1 score while maintaining high precision.

Although the model improved maintenance detection, some maintenance cases are still missed. More informative and independently available machine data may be required to improve performance further.

The trained model is saved in:

`saved_model/maintenance_model.joblib`

The saved file contains the fitted preprocessing pipeline, classification model, prediction threshold and required input features.

The model was successfully reloaded and reproduced the evaluation results for all 20,000 test readings without retraining.

## Configuration Files

The pipeline can be configured without modifying the training functions.

| File                          | Purpose                                                         |
| ----------------------------- | --------------------------------------------------------------- |
| `src/config.json`             | Dataset paths, input features, split sizes and model parameters |
| `src/cleaning_config.json`    | Data cleaning settings                                          |
| `src/tuning_config.json`      | Hyperparameter search settings                                  |
| `src/final_model_config.json` | Final model and selected feature settings                       |

Class balancing and feature engineering can be enabled or disabled in `src/config.json`.

## Development Environment

The project uses Python, VS Code, Git and Docker.

### Docker Development

Requirements:

- Docker Desktop
- Visual Studio Code
- VS Code Dev Containers extension

Start Docker Desktop and open the project folder in VS Code.

Open the Command Palette using Ctrl + Shift + P and select:

`Dev Containers: Reopen in Container`

The development container configuration is stored in `.devcontainer/devcontainer.json`.

Alternatively, the Docker environment can be started from the VS Code PowerShell terminal using:

```powershell
docker build -t egt309-ml .
docker run --rm -it -v "${PWD}:/app" egt309-ml bash
```

### Running EDA

1. Open `eda.ipynb`.
2. Select the appropriate Python kernel.
3. Click Run All.

When using the Docker development container, select the Python interpreter at `/usr/local/bin/python`.

## Running the Pipeline

Ensure the dataset is located at `data/proj_machine_readings.csv`.

Build the Docker image from the project root:

```powershell
docker build -t egt309-ml .
```

Run the complete pipeline:

```powershell
docker run --rm -v "${PWD}:/app" egt309-ml bash run.sh
```

This trains and evaluates all three experimental models before training and saving the selected final model.

The bind mount allows generated results and models to be saved on the host computer.

### Individual Experiments

The following commands can be executed inside the Docker container.

Normal model training:

```bash
python -m src.main
```

Hyperparameter tuning:

```bash
python -m src.main --tune
```

Threshold optimisation:

```bash
python -m src.main --optimise-thresholds
```

Hyperparameter tuning and threshold optimisation:

```bash
python -m src.main --tune --optimise-thresholds
```

Final model training:

```bash
python -m src.main --final
```

## Automated Testing

A total of 23 automated tests are provided.

| Test file                      | Tests |
| ------------------------------ | ----: |
| `test_data_cleaning.py`        |    13 |
| `test_pipeline_integration.py` |     1 |
| `test_model_pipeline.py`       |     9 |

The tests cover data cleaning, input validation, SQLite ingestion, chronological splitting, feature engineering, evaluation metrics and model training.

To run the tests:

```powershell
docker run --rm egt309-ml python -m unittest discover -s tests -v
```

All 23 tests passed successfully in a freshly built Docker image.

## Project Outputs

| Location                    | Contents                                  |
| --------------------------- | ----------------------------------------- |
| `results/`                  | Experiment results and confusion matrices |
| `results/final/`            | Final model evaluation                    |
| `results/feature_analysis/` | Feature importance results                |
| `results/feature_audit/`    | Feature selection investigation           |
| `saved_model/`              | Trained machine learning model            |
| `data/machine_readings.db`  | Generated SQLite database                 |

Generated models, databases and experimental results are excluded from version control.

## Version Control

The project uses three GitHub branches:

- `main`: Integrated project
- `task-1`: EDA and data cleaning
- `task-2`: Machine learning pipeline

Changes are committed and tested throughout development before being integrated into the main branch.

GitHub repository:

https://github.com/Jcgy7/EGT309-Predictive-Maintenance

## Limitations

- The generation process of the dataset is unknown.
- Predicted remaining life is related to the maintenance decision rule. Its independent availability must be verified before real-world deployment.
- The model identifies maintenance requirements rather than predicting the exact time of machine failure.
- Recall remains limited despite the improvements in overall classification performance.
- Vibration correction assumes that vibration represents magnitude.
- The thresholds identified during EDA are specific to this dataset and may not represent actual industrial operating limits.
- The full dataset was explored during EDA, and sensor-only test results were examined before expanded feature selection was completed.
- Future changes to Python library versions may affect reproducibility.
