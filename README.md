# EGT309 - Predictive Maintenance

## Project Overview

This project aims to develop a machine learning pipeline to predict
whether a machine requires maintenance using sensor readings and
derived data.

The objective is to identify maintenance requirements early to
reduce unexpected machine failures and production downtime.

## Dataset

The dataset contains 100,000 readings from 50 machines with
13 columns.

The target variable is `maintenance_required`:

- 0: Maintenance not required
- 1: Maintenance required

The original dataset should be placed at:

`data/proj_machine_readings.csv`

The dataset is not included in the public repository.

## Exploratory Data Analysis

The EDA is documented in `eda.ipynb`.

### Key Findings

- 14,000 temperature readings are missing (14%).
- 6,703 vibration readings are negative.
- Most negative vibration readings occur at every 15th row,
  suggesting a systematic sign error.
- No duplicate observations were identified.
- 19.7% of observations require maintenance, indicating
  class imbalance.
- Temperature and vibration outliers have higher maintenance
  requirement rates.
- Anomaly flag and downtime risk are highly correlated.
- Higher temperature, higher vibration and lower predicted
  remaining life are associated with maintenance requirements.
- Some derived features may introduce data leakage.

## Data Cleaning

Data cleaning is implemented in `src/data_cleaning.py`
using the DataCleaner class.

| Issue | Method | Justification |
|---|---|---|
| Missing temperature | Mean imputation | Approximately symmetrical distribution |
| Negative vibration | Absolute value | Preserve vibration magnitude |
| Sensor outliers | Retain | Potential indicators of machine problems |
| Duplicate rows | No removal required | No duplicates detected |
| Timestamp | Datetime conversion | Supports chronological splitting |

The cleaner learns the temperature imputation value from
training data only. The same value is applied to testing data
to prevent data leakage during imputation.

The original dataset is not modified.

### Cleaning Configuration

Cleaning settings are stored in `src/cleaning_config.json`.

The available settings are:

- temperature_strategy: mean or median
- correct_negative_vibration: true or false

Mean imputation and vibration correction are enabled by default.

## Development Environment

The project uses Python, VS Code and Docker.

### Local Development

Create a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Docker Development

Requirements:

- Docker Desktop
- Visual Studio Code
- VS Code Dev Containers extension

Start Docker Desktop and open the project folder in VS Code.

Open the Command Palette using Ctrl + Shift + P and select:

`Dev Containers: Reopen in Container`

The configuration is stored in `.devcontainer/devcontainer.json`.

The development container uses the project Dockerfile and
provides a Linux environment with the required Python libraries.

### Running EDA

1. Open `eda.ipynb`.
2. Select the appropriate Python kernel.
3. Click Run All.

When using the Docker development container, select the
Python interpreter at `/usr/local/bin/python`.

## Testing

Automated tests are provided in `tests/test_data_cleaning.py`.

Run the tests from the project root:

```bash
python -m unittest discover -s tests -v
```

All 14 automated tests passed in both the Windows virtual
environment and Docker development container.

The tests include 13 data cleaning unit tests and one
scikit-learn pipeline integration test.

The integration test verifies that DataCleaner works with
StandardScaler and LogisticRegression while preserving
training-only imputation.   

The tests cover:

- Mean and median imputation
- Vibration correction
- Timestamp conversion
- Input validation
- Configuration settings
- Preservation of original data
- Preservation of row count
- Training-based imputation

## Model Development

The proposed models are Logistic Regression, Random Forest
and Gradient Boosting.

Logistic Regression provides an interpretable baseline,
while tree-based models can capture nonlinear relationships
identified during EDA.

Final feature engineering, model tuning, evaluation and
pipeline execution instructions will be added after model
development.

## Version Control

The project uses three GitHub branches:

- main: Integrated project
- task-1: EDA and data cleaning
- task-2: Machine learning pipeline

Changes are committed and tested throughout development
before integration into the main branch.

## Limitations

The generation process and availability of derived features
are unknown. These features must be assessed for potential
data leakage.

Vibration correction assumes that vibration represents magnitude.

The sensor thresholds identified during EDA are specific to
the provided dataset and are not established industrial limits.

The full dataset was explored during EDA, so model evaluation
represents retrospective testing.