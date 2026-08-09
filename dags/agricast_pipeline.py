import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from src.explain import main as explain_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_cleaning import main as clean_data
from src.data_validation import main as validate_raw_data
from src.feature_engineering import main as create_features
from src.train import main as train_model


with DAG(
    dag_id="agricast_pipeline",
    description=(
        "AgriCast ML pipeline: data cleaning, "
        "feature engineering, and model training"
    ),
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["agriculture", "forecasting", "ml"],
) as dag:

    validate = PythonOperator(
        task_id="data_validation",
        python_callable=validate_raw_data,
    )

    clean = PythonOperator(
        task_id="data_cleaning",
        python_callable=clean_data,
    )

    features = PythonOperator(
        task_id="feature_engineering",
        python_callable=create_features,
    )

    train = PythonOperator(
        task_id="model_training",
        python_callable=train_model,
    )

    shap_explainability = PythonOperator(
    task_id="shap_explainability",
    python_callable=explain_main,
    )

    validate >> clean >> features >> train >> shap_explainability
