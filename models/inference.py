
import importlib.util
import sys
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

MODELS_DIR = Path(__file__).resolve().parent

SUPERVISED_PATH = MODELS_DIR / "supervised" / "predict.py"
UNSUPERVISED_PATH = MODELS_DIR / "unsupervised" / "predict.py"
SEMI_SUPERVISED_PATH = (
    MODELS_DIR / "semi-supervised" / "parkinson_pipeline.py"
)


# --------------------------------------------------
# 2. Dynamic module loader
# --------------------------------------------------

def load_module(module_name, file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Module not found: {file_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name, file_path
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


# --------------------------------------------------
# 3. Load inference modules
# --------------------------------------------------

supervised_module = load_module(
    "supervised_predict_module",
    SUPERVISED_PATH
)

unsupervised_module = load_module(
    "unsupervised_predict_module",
    UNSUPERVISED_PATH
)

semi_supervised_module = load_module(
    "semi_supervised_predict_module",
    SEMI_SUPERVISED_PATH
)


# --------------------------------------------------
# 4. Unified prediction interface
# --------------------------------------------------

def predict(
    model_type,
    data=None,
    data_type="clinical",
    algorithm="random_forest",
    clinical_data=None,
    pca_data=None
):

    model_type = model_type.lower().replace("_", "-")

    # Supervised prediction
    if model_type == "supervised":

        if data is None:
            raise ValueError(
                "Supervised prediction requires data."
            )

        return supervised_module.predict(
            data=data,
            data_type=data_type,
            algorithm=algorithm
        )

    # Unsupervised prediction
    elif model_type == "unsupervised":

        if data is None:
            raise ValueError(
                "Unsupervised prediction requires data."
            )

        return unsupervised_module.predict(
            data=data,
            data_type=data_type
        )

    # Semi-supervised prediction
    elif model_type == "semi-supervised":

        if clinical_data is None or pca_data is None:
            raise ValueError(
                "Semi-supervised prediction requires "
                "clinical_data and pca_data."
            )

        return semi_supervised_module.predict_new_patient(
            clinical_data=clinical_data,
            pca_data=pca_data
        )

    else:
        raise ValueError(
            "Invalid model_type. Choose: "
            "'supervised', 'unsupervised', or 'semi-supervised'."
        )
