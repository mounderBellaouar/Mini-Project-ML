
import joblib
import pandas as pd
from pathlib import Path

# Models directory
BASE_DIR = Path(__file__).resolve().parent

# Available models
MODEL_PATHS = {
    "clinical": {
        "logistic_regression": BASE_DIR / "clinical" / "logistic_regression.joblib",
        "random_forest": BASE_DIR / "clinical" / "random_forest.joblib",
        "svm": BASE_DIR / "clinical" / "svm.joblib",
    },
    "movement": {
        "logistic_regression": BASE_DIR / "movement" / "logistic_regression.joblib",
        "random_forest": BASE_DIR / "movement" / "random_forest.joblib",
        "svm": BASE_DIR / "movement" / "svm.joblib",
    },
    "combined": {
        "logistic_regression": BASE_DIR / "combined" / "logistic_regression.joblib",
        "random_forest": BASE_DIR / "combined" / "random_forest.joblib",
        "svm": BASE_DIR / "combined" / "svm.joblib",
    }
}

# Expected number of input features
EXPECTED_FEATURES = {
    "clinical": 34,
    "movement": 1064,
    "combined": 1098
}


def predict(data, data_type="clinical", algorithm="random_forest"):
    """
    Predict Parkinson's disease using a saved supervised model.

    Parameters:
        data: Dictionary containing feature names and values.
        data_type: clinical, movement, or combined.
        algorithm: logistic_regression, random_forest, or svm.

    Returns:
        Dictionary containing prediction and condition.
    """

    if data_type not in MODEL_PATHS:
        raise ValueError("Invalid data_type.")

    if algorithm not in MODEL_PATHS[data_type]:
        raise ValueError("Invalid algorithm.")

    model_path = MODEL_PATHS[data_type][algorithm]

    # Load model
    model = joblib.load(model_path)

    # Convert input to DataFrame
    input_df = pd.DataFrame([data])

    # Get expected feature names
    expected_columns = list(model.feature_names_in_)

    # Validate input features
    missing = set(expected_columns) - set(input_df.columns)
    extra = set(input_df.columns) - set(expected_columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    # Preserve training feature order
    input_df = input_df[expected_columns]

    # Convert Boolean values to numeric values
    bool_columns = input_df.select_dtypes(include=["bool"]).columns
    input_df[bool_columns] = input_df[bool_columns].astype(int)

    # Validate feature count
    if len(expected_columns) != EXPECTED_FEATURES[data_type]:
        raise ValueError("Model feature configuration mismatch.")

    # Make prediction
    prediction = int(model.predict(input_df)[0])

    result = {
        "prediction": prediction,
        "condition": "Parkinson" if prediction == 1 else "Healthy",
        "model": algorithm,
        "data_type": data_type
    }

    # Get probabilities if supported
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]

        result["probabilities"] = {
            "healthy": float(probabilities[0]),
            "parkinson": float(probabilities[1])
        }

    return result
