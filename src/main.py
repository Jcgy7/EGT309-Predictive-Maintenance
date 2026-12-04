import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_loader import DataLoader
from src.data_split import split_data
from src.train import ModelTrainer
from src.model_comparison import compare_models
from src.model_tuning import tune_model
from src.final_model import train_final_model


def main() -> None:
    """Run the machine learning pipeline."""

    # Allow optional optimisation and final training from the command line
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning"
    )

    parser.add_argument(
        "--optimise-thresholds",
        action="store_true",
        help="Optimise classification thresholds"
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Train, evaluate and save the selected final model"
    )

    args = parser.parse_args()

    # Prevent experimental tuning during final model evaluation
    if args.final and (args.tune or args.optimise_thresholds):
        parser.error(
            "--final cannot be combined with optimisation arguments."
        )

    # Load pipeline and data cleaning settings
    config_dir = Path(__file__).parent

    with open(config_dir / "config.json", "r") as file:
        config = json.load(file)

    with open(config_dir / "cleaning_config.json", "r") as file:
        cleaning_config = json.load(file)

    # Load the dataset using SQLite
    loader = DataLoader(
        config["csv_path"],
        config["db_path"]
    )
    df = loader.load_data()

    print("Data loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Split the dataset chronologically
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df,
        config["feature_columns"],
        config["target_column"],
        config["test_size"],
        config["validation_size"]
    )

    print("\nData split successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Testing samples: {len(X_test)}")

    # Train the selected final model using all development data
    if args.final:
        with open(config_dir / "final_model_config.json", "r") as file:
            final_config = json.load(file)

        X_development = pd.concat([X_train, X_val])
        y_development = pd.concat([y_train, y_val])

        metrics = train_final_model(
            X_development,
            y_development,
            X_test,
            y_test,
            config,
            cleaning_config,
            final_config
        )

        print("\nFinal test results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        return

    # Read experimental settings
    balance_classes = config["balance_classes"]
    engineer_features = config["engineer_features"]

    experiment_names = {
        (False, False): "baseline",
        (True, False): "balanced",
        (False, True): "engineered",
        (True, True): "combined"
    }

    experiment_name = experiment_names[
        (balance_classes, engineer_features)
    ]

    # Use unweighted models for hyperparameter tuning
    if args.tune:
        balance_classes = False
        engineer_features = False
        experiment_name = "tuned"

    # Preserve previous experiment results
    if args.optimise_thresholds:
        experiment_name += "_threshold"

    print(f"\nRunning experiment: {experiment_name}")

    trainer = ModelTrainer(
        config["random_state"],
        config["model_parameters"],
        cleaning_config,
        balance_classes=balance_classes,
        engineer_features=engineer_features
    )

    output_dir = Path("results") / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.tune:
        with open(config_dir / "tuning_config.json", "r") as file:
            tuning_config = json.load(file)

        # Feature engineering performed best for Logistic Regression
        engineered_trainer = ModelTrainer(
            config["random_state"],
            config["model_parameters"],
            cleaning_config,
            engineer_features=True
        )

        trainer.models["Logistic Regression"] = (
            engineered_trainer.models["Logistic Regression"]
        )

        tuning_results = {}

        # Find the best parameters for each model
        for name, model in trainer.models.items():
            print(f"\nTuning {name}...")

            search = tune_model(
                model,
                X_train,
                y_train,
                tuning_config["parameter_grids"][name],
                tuning_config["n_splits"]
            )

            # Ensure the tuned estimator remains a complete pipeline
            best_model = search.best_estimator_

            if not isinstance(best_model, Pipeline):
                raise TypeError(f"{name} did not return a valid pipeline.")

            trainer.models[name] = best_model

            tuning_results[name] = {
                "best_parameters": search.best_params_,
                "cv_f1_score": float(search.best_score_),
                "engineer_features": name == "Logistic Regression"
            }

            # Save every tested parameter combination
            filename = name.lower().replace(" ", "_")

            pd.DataFrame(search.cv_results_).to_csv(
                output_dir / f"{filename}_cv_results.csv",
                index=False
            )

        # Record the selected parameters for reproducibility
        with open(output_dir / "best_parameters.json", "w") as file:
            json.dump(tuning_results, file, indent=4)

    else:
        trainer.train(X_train, y_train)

    # Compare models using validation data only
    comparison = compare_models(
        trainer,
        X_val,
        y_val,
        str(output_dir),
        optimise_thresholds=args.optimise_thresholds
    )

    print(f"\n{experiment_name.capitalize()} model comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()