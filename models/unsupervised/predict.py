
import json
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_CONFIG = {
    "clinical": (
        "clinical_only_kmeans.joblib",
        "clinical_only_schema.json"
    ),
    "movement": (
        "movement_only_kmeans.joblib",
        "movement_only_schema.json"
    ),
    "pca": (
        "pca_only_kmeans.joblib",
        "pca_only_schema.json"
    ),
    "clinical_pca": (
        "clinical_pca_kmeans.joblib",
        "clinical_pca_schema.json"
    ),
    "clinical_movement": (
        "clinical_movement_kmeans.joblib",
        "clinical_movement_schema.json"
    )
}


def predict(data, data_type="clinical"):
    """
    Predict K-Means clusters for new patients.

    data:
        Dictionary for one patient or a pandas DataFrame.

    data_type:
        clinical, movement, pca, clinical_pca,
        or clinical_movement.
    """

    if data_type not in MODEL_CONFIG:
        raise ValueError(
            f"Invalid data_type. Available: {list(MODEL_CONFIG)}"
        )

    model_file, schema_file = MODEL_CONFIG[data_type]

    # Load model
    model = joblib.load(BASE_DIR / model_file)

    # Load feature schema
    with open(BASE_DIR / schema_file, "r", encoding="utf-8") as f:
        schema = json.load(f)

    expected_columns = schema["features"]

    # Convert input to DataFrame
    if isinstance(data, dict):
        input_df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        input_df = data.copy()
    else:
        raise TypeError("data must be a dictionary or DataFrame.")

    # One-Hot Encoding for clinical categorical features
    categorical_columns = [
        col for col in ["gender", "handedness"]
        if col in input_df.columns
    ]

    if categorical_columns:
        input_df = pd.get_dummies(
            input_df,
            columns=categorical_columns,
            dtype=int
        )

    # Add missing dummy columns with zero values
    dummy_columns = [
        "gender_female",
        "gender_male",
        "handedness_left",
        "handedness_right"
    ]

    for col in dummy_columns:
        if col in expected_columns and col not in input_df.columns:
            input_df[col] = 0

    # Validate features
    missing = set(expected_columns) - set(input_df.columns)
    extra = set(input_df.columns) - set(expected_columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    # Preserve training feature order
    input_df = input_df[expected_columns]

    # Convert Boolean values to integers
    bool_columns = input_df.select_dtypes(include=["bool"]).columns
    input_df[bool_columns] = input_df[bool_columns].astype(int)

    # Predict clusters
    clusters = model.predict(input_df)

    # Return one patient's result
    if len(clusters) == 1:
        return {
            "cluster": int(clusters[0]),
            "model": "kmeans",
            "data_type": data_type
        }

    # Return multiple patients' results
    return {
        "clusters": clusters.astype(int).tolist(),
        "model": "kmeans",
        "data_type": data_type
    }
