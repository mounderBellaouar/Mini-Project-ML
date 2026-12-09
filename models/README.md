# Parkinson's Disease ML Models --- Integration Guide

This folder contains the trained machine-learning models and the Python
inference code intended to be called by the project's backend.

The backend should **load and call the inference functions**. It should
not retrain the models or reimplement their preprocessing.

> **Important medical limitation:** These models are research prototypes
> trained and evaluated on the PADS dataset. Their outputs are not
> medical diagnoses and must not be used as a substitute for assessment
> by a qualified clinician. In particular, the semi-supervised model
> showed weak evaluation results and should remain experimental unless
> it is independently validated.

------------------------------------------------------------------------

## 1. Folder structure

``` text
models/
├── inference.py
├── supervised/
│   ├── predict.py
│   ├── clinical/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   └── svm.joblib
│   ├── movement/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   └── svm.joblib
│   └── combined/
│       ├── logistic_regression.joblib
│       ├── random_forest.joblib
│       └── svm.joblib
├── unsupervised/
│   ├── predict.py
│   ├── clinical_only_kmeans.joblib
│   ├── movement_only_kmeans.joblib
│   ├── pca_only_kmeans.joblib
│   ├── clinical_pca_kmeans.joblib
│   ├── clinical_movement_kmeans.joblib
│   ├── clinical_only_schema.json
│   ├── movement_only_schema.json
│   ├── pca_only_schema.json
│   ├── clinical_pca_schema.json
│   ├── clinical_movement_schema.json
│   └── deployment_models_evaluation.csv
└── semi-supervised/
    ├── parkinson_pipeline.py
    └── inductive/
        └── parkinson_pipeline.joblib
```

Keep the Python files, model bundles (`.joblib`), and schema files
(`.json`) together in this structure. The inference code uses paths
relative to its own file location.

------------------------------------------------------------------------

## 2. How the backend uses the models

The intended flow is:

1.  The frontend collects clinical information and/or smartwatch
    movement data.
2.  The backend validates and prepares the input.
3.  The responsible preprocessing component extracts the exact features
    expected by the selected model.
4.  The backend calls `predict()` from `inference.py`.
5.  The inference module loads the selected saved model and returns a
    Python dictionary.
6.  The backend converts that dictionary to a JSON API response.
7.  The frontend displays the result with the appropriate
    research/medical disclaimer.

The models do **not** consume the original PADS JSON files or raw
smartwatch time-series files directly. They expect prepared feature
values.

------------------------------------------------------------------------

## 3. Unified inference function

The unified interface is defined in `inference.py`:

``` python
predict(
    model_type,
    data=None,
    data_type="clinical",
    algorithm="random_forest",
    clinical_data=None,
    pca_data=None
)
```

Supported `model_type` values:

-   `"supervised"`
-   `"unsupervised"`
-   `"semi-supervised"`

The function also accepts `"semi_supervised"` because underscores are
converted to hyphens internally.

### Importing the interface

If the backend project can import the `models` directory as a Python
package, it may use:

``` python
from models.inference import predict
```

For that import style, ensure the project/package layout supports it
(for example, add an appropriate `__init__.py` where needed).

Otherwise, load `inference.py` by its file path:

``` python
import importlib.util
import sys
from pathlib import Path

models_dir = Path("/absolute/path/to/project/models")
inference_path = models_dir / "inference.py"

spec = importlib.util.spec_from_file_location(
    "inference_module",
    inference_path
)
inference_module = importlib.util.module_from_spec(spec)
sys.modules["inference_module"] = inference_module
spec.loader.exec_module(inference_module)

predict = inference_module.predict
```

Replace `/absolute/path/to/project/models` with the actual location in
the backend environment. Do not hard-code a developer's personal Windows
path in the deployed application.

------------------------------------------------------------------------

## 4. Supervised models

Available data types:

  `data_type`      Expected input feature count Description
  -------------- ------------------------------ ---------------------------------------
  `"clinical"`                               34 Clinical and questionnaire features
  `"movement"`                            1,064 Extracted movement features
  `"combined"`                            1,098 34 clinical + 1,064 movement features

Available algorithms:

-   `"logistic_regression"`
-   `"random_forest"`
-   `"svm"`

Example --- clinical Random Forest:

``` python
result = predict(
    model_type="supervised",
    data=clinical_features,
    data_type="clinical",
    algorithm="random_forest"
)
```

Example --- movement SVM:

``` python
result = predict(
    model_type="supervised",
    data=movement_features,
    data_type="movement",
    algorithm="svm"
)
```

Example --- combined Logistic Regression:

``` python
result = predict(
    model_type="supervised",
    data=combined_features,
    data_type="combined",
    algorithm="logistic_regression"
)
```

`data` can be a dictionary, pandas Series, or pandas DataFrame according
to the supervised inference function. For a single participant, a
dictionary is a convenient API-to-inference representation.

Typical result:

``` python
{
    "prediction": 0,
    "condition": "Healthy",
    "model": "random_forest",
    "data_type": "clinical",
    "probabilities": {
        "healthy": 0.97,
        "parkinson": 0.03
    }
}
```

The class encoding used by these models is:

-   `0` = Healthy
-   `1` = Parkinson

Probabilities are returned when the selected estimator supports
`predict_proba`. They are model scores/probability estimates, not
calibrated clinical risk estimates.

------------------------------------------------------------------------

## 5. Unsupervised models

Available data types:

  ---------------------------------------------------------------------------
  `data_type`               Raw input feature count Model feature count after
                                                                     encoding
  ----------------------- ------------------------- -------------------------
  `"clinical"`                                   34                        36

  `"movement"`                                1,064                     1,064

  `"pca"`                                        50                        50

  `"clinical_pca"`                               84                        86

  `"clinical_movement"`                       1,098                     1,100
  ---------------------------------------------------------------------------

The clinical input contains categorical `gender` and `handedness`
fields. The unsupervised inference code applies one-hot encoding, which
expands the 34 clinical columns to 36 model features. The combined
clinical data types are expanded in the same way.

Examples:

``` python
clinical_cluster = predict(
    model_type="unsupervised",
    data=clinical_features,
    data_type="clinical"
)

movement_cluster = predict(
    model_type="unsupervised",
    data=movement_features,
    data_type="movement"
)

pca_cluster = predict(
    model_type="unsupervised",
    data=pca_features,
    data_type="pca"
)
```

Typical result:

``` python
{
    "cluster": 1,
    "model": "kmeans",
    "data_type": "clinical"
}
```

**A cluster number is not a diagnosis.** Cluster `0` and cluster `1` are
arbitrary group identifiers. Do not display them as Healthy/Parkinson
unless a separate, validated interpretation has been established.

------------------------------------------------------------------------

## 6. Semi-supervised model

The semi-supervised inference function requires two dictionaries:

-   `clinical_data`: the clinical feature values required by the saved
    pipeline.
-   `pca_data`: the PCA feature values required by the saved pipeline.

Example:

``` python
result = predict(
    model_type="semi-supervised",
    clinical_data=clinical_features,
    pca_data=pca_features
)
```

Typical result:

``` python
{
    "prediction": 0,
    "condition": "Healthy"
}
```

The saved pipeline applies its stored clinical preprocessing and PCA
scaling before prediction. Supply the expected original feature names
and values; do not manually scale these inputs again.

**Deployment recommendation:** keep this model disabled or clearly
marked experimental until its performance is improved and independently
validated. Its previous evaluation showed weak class balance
performance, so its output should not be presented as a reliable
clinical prediction.

------------------------------------------------------------------------

## 7. Feature preparation contract

This is the most important integration requirement.

The backend must provide the exact feature columns expected by the
model:

  -----------------------------------------------------------------------
  Input type                          Required preparation
  ----------------------------------- -----------------------------------
  Clinical                            Build the 34 expected clinical
                                      fields, including the categorical
                                      values in the expected format

  Movement                            Extract the 1,064 movement features
                                      using the agreed feature-extraction
                                      procedure

  PCA                                 Apply the same fitted PCA
                                      transformation used during training
                                      and provide the 50 expected
                                      components

  Combined                            Join the required clinical and
                                      movement features in the agreed
                                      schema

  Clinical + PCA                      Combine the 34 clinical fields and
                                      50 PCA components

  Clinical + Movement                 Combine the 34 clinical fields and
                                      1,064 movement features
  -----------------------------------------------------------------------

Additional rules:

-   Use the exact feature names expected by the saved model/schema.
-   Do not include participant metadata such as `id`, `condition`, or
    `target` unless the relevant model explicitly expects it. The
    current model inputs do not use these metadata columns.
-   Do not replace missing values with arbitrary values. Agree on a
    missing-data policy consistent with training.
-   Do not change units, sampling assumptions, feature definitions,
    categorical encodings, or feature order without checking the
    training pipeline.
-   For PCA, use the fitted transformation from training. Do not fit a
    new PCA transformation independently for each participant or
    request.
-   The movement feature extraction and PCA transformation must be
    supplied by the responsible data-processing component. They are not
    performed on raw smartwatch signals by the unified inference
    function.

The schema JSON files in `unsupervised/` describe the feature columns
expected by the corresponding unsupervised models. The supervised models
also rely on their saved feature names and preprocessing pipelines.

------------------------------------------------------------------------

## 8. Example backend API usage

A simplified Django REST Framework-style example:

``` python
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from models.inference import predict


class ClinicalPredictionView(APIView):
    def post(self, request):
        clinical_features = request.data.get("clinical_features")

        if not isinstance(clinical_features, dict):
            return Response(
                {"error": "clinical_features must be an object."},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            result = predict(
                model_type="supervised",
                data=clinical_features,
                data_type="clinical",
                algorithm="random_forest"
            )
            return Response(result, status=status.HTTP_200_OK)

        except (ValueError, TypeError, KeyError) as exc:
            return Response(
                {"error": str(exc)},
                status=status.HTTP_400_BAD_REQUEST
            )
```

This is an integration example, not a complete production endpoint. The
backend team must add authentication, request serializers, logging,
appropriate exception handling, rate limiting, and API tests.

A corresponding request body could look like:

``` json
{
  "clinical_features": {
    "age": 56,
    "gender": "Male",
    "handedness": "Right"
  }
}
```

This JSON is only a partial illustration. A real request must contain
**all required clinical feature fields** with the exact names and valid
values. Do not send this incomplete example to the model.

------------------------------------------------------------------------

## 9. Dependencies and environment

The inference code uses Python libraries including:

``` bash
pip install numpy pandas scikit-learn joblib
```

The backend team must also check the exact versions used when the models
were trained and saved. In particular, `scikit-learn`, NumPy, and Python
version compatibility can affect loading serialized `.joblib` files.

Recommended handoff:

1.  Record the working Python and package versions from the training
    environment.
2.  Create a `requirements.txt` or lock file with those tested versions.
3.  Install them in a clean virtual environment.
4.  Test loading every model from the backend project.
5.  Run the integration tests using representative valid feature
    records.

Do not assume that a model loading successfully in a notebook guarantees
that it will load in the backend deployment environment.

------------------------------------------------------------------------

## 10. Validation and testing checklist

Before integrating into the application, the team should verify:

-   [ ] All `.joblib`, `.py`, and `.json` files are included in the
    delivery.
-   [ ] The inference module imports from the backend environment.
-   [ ] All model paths resolve without depending on the current working
    directory.
-   [ ] Clinical inputs contain the expected 34 feature fields.
-   [ ] Movement inputs contain the expected 1,064 feature fields.
-   [ ] PCA inputs contain the expected 50 components.
-   [ ] Combined inputs follow the documented feature schema.
-   [ ] Missing and invalid values are handled consistently.
-   [ ] Each supervised algorithm and data type is tested.
-   [ ] Each unsupervised data type is tested.
-   [ ] The semi-supervised model is kept experimental until further
    validation.
-   [ ] API responses are JSON serializable.
-   [ ] The frontend clearly distinguishes predictions from clusters and
    displays appropriate limitations.

The successful notebook integration tests confirmed that the unified
interface could call the three inference paths on the tested participant
inputs. The backend team should still repeat these tests in its own
environment with representative, valid records.

------------------------------------------------------------------------

## 11. Ownership and responsibilities

  -----------------------------------------------------------------------
  Responsibility                      Suggested owner
  ----------------------------------- -----------------------------------
  Model training and evaluation       ML team

  Saved model files and inference     ML team
  code                                

  Feature definitions and input       ML team + data-processing team
  schema                              

  Raw smartwatch signal processing    Data-processing team

  PCA transformation and feature      Data-processing / ML team
  generation                          

  API endpoints and request           Backend team
  validation                          

  Database and authentication         Backend team

  User interface and result           Frontend team
  presentation                        

  End-to-end integration tests        ML + Backend + Frontend teams
  -----------------------------------------------------------------------

The feature definitions and preprocessing steps must be agreed jointly.
The backend team should not independently recreate feature extraction or
PCA without validating that its output matches the training pipeline.

------------------------------------------------------------------------

## 12. Important limitations

-   These are research models, not clinically validated diagnostic
    systems.
-   A prediction of `Healthy` does not rule out Parkinson's disease.
-   A prediction of `Parkinson` does not establish a diagnosis.
-   Unsupervised cluster IDs do not correspond automatically to disease
    labels.
-   The semi-supervised model is experimental given its previous
    evaluation results.
-   Model performance on the original evaluation split does not
    guarantee performance on new users, devices, hospitals, or
    populations.
-   Any real clinical use requires appropriate external validation,
    clinical oversight, privacy/security review, and regulatory
    assessment.

For questions about expected feature names, preprocessing, or model
behavior, consult the ML team before changing the input pipeline.
