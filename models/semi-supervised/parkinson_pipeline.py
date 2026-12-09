
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Locate the saved model
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "inductive" / "parkinson_pipeline.joblib"
)


# Load the trained model and preprocessing tools
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
clinical_preprocessor = bundle["clinical_preprocessor"]
pca_scaler = bundle["pca_scaler"]

clinical_columns = bundle["clinical_columns"]
pca_columns = bundle["pca_columns"]


def predict_new_patient(clinical_data, pca_data):

    # Convert input data to DataFrames
    clinical_df = pd.DataFrame([clinical_data])
    pca_df = pd.DataFrame([pca_data])

    # Check and order the features
    clinical_df = clinical_df[clinical_columns]
    pca_df = pca_df[pca_columns]

    # Preprocess clinical and PCA data
    clinical_processed = clinical_preprocessor.transform(
        clinical_df
    )

    pca_processed = pca_scaler.transform(pca_df)

    # Combine the features
    X_new = np.hstack([
        clinical_processed,
        pca_processed
    ])

    # Make prediction
    prediction = int(model.predict(X_new)[0])

    return {
        "prediction": prediction,
        "condition": "Parkinson" if prediction == 1 else "Healthy"
    }
