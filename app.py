import os
import warnings
import sys

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.datasets import load_wine
from urllib.parse import urlparse
import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn

import logging
import inspect
from pathlib import Path

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def load_wine_quality_data():
    local_csv = Path(__file__).resolve().parent / "data" / "winequality-red.csv"
    csv_urls = (
        "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    )

    if local_csv.exists():
        return pd.read_csv(local_csv, sep=";")

    for csv_url in csv_urls:
        try:
            data = pd.read_csv(csv_url, sep=";")
            local_csv.parent.mkdir(exist_ok=True)
            data.to_csv(local_csv, sep=";", index=False)
            return data
        except Exception as e:
            logger.warning("Unable to read CSV from %s. Error: %s", csv_url, e)

    try:
        logger.warning(
            "Using sklearn's bundled wine dataset because winequality-red.csv is unavailable."
        )
        wine = load_wine(as_frame=True)
        data = wine.frame.rename(columns={"target": "quality"})
        data["quality"] = data["quality"] + 5
        return data
    except Exception as e:
        logger.exception(
            "Unable to load any wine dataset. Error: %s",
            e,
        )
        raise SystemExit(
            "Dataset not found. Connect to the internet once, or manually place "
            f"winequality-red.csv at: {local_csv}"
        ) from e


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # For remote tracking server only (DAGsHub). Set this before start_run so
    # the run is created in the same backend used by all logging calls.
    #remote_server_uri = "https://dagshub.com/krishnaik06/mlflowexperiments.mlflow"
    #mlflow.set_tracking_uri(remote_server_uri)
    
    

    # Read the wine-quality csv file from local cache, or download it once.
    data = load_wine_quality_data()

    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = train_test_split(data)

    # The predicted column is "quality" which is a scalar from [3, 9]
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    with mlflow.start_run():
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        predicted_qualities = lr.predict(test_x)

        (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

        print("Elasticnet model (alpha={:f}, l1_ratio={:f}):".format(alpha, l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)

        #predictions = lr.predict(train_x)
        #signature = infer_signature(train_x, predictions)

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        log_model_params = inspect.signature(mlflow.sklearn.log_model).parameters
        model_path_arg = {"name": "model"} if "name" in log_model_params else {"artifact_path": "model"}

        # Model registry does not work with file store
        if tracking_url_type_store != "file":
            # Register the model
            # There are other ways to use the Model Registry, which depends on the use case,
            # please refer to the doc for more information:
            # https://mlflow.org/docs/latest/model-registry.html#api-workflow
            mlflow.sklearn.log_model(
                lr,
                registered_model_name="ElasticnetWineModel",
                **model_path_arg,
            )
        else:
            mlflow.sklearn.log_model(lr, **model_path_arg)
