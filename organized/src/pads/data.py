"""Loading the tables and building the two combined versions.

Version names used everywhere (same as cv_threshold_evaluation.ipynb):
    clinical, movement, spectrum_pca, clinical+movement (version A), clinical+pca (version B)
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .paths import DATA

CLIN_COLS = (["age", "gender", "handedness", "appearance_in_kinship"]
             + [f"NMS_{i:02d}" for i in range(1, 31)])
NMS_COLS = CLIN_COLS[4:]
NMS_SHORT = {
    "NMS_01": "drooling", "NMS_02": "smell/taste loss", "NMS_03": "swallowing problems",
    "NMS_04": "nausea", "NMS_05": "constipation", "NMS_06": "bowel incontinence",
    "NMS_07": "incomplete bowel emptying", "NMS_08": "urinary urgency", "NMS_09": "night urination",
    "NMS_10": "unexplained pain", "NMS_11": "weight change", "NMS_12": "memory problems",
    "NMS_13": "loss of interest", "NMS_14": "hallucinations", "NMS_15": "poor concentration",
    "NMS_16": "sadness", "NMS_17": "anxiety", "NMS_18": "change in sex interest",
    "NMS_19": "sexual difficulty", "NMS_20": "dizziness on standing", "NMS_21": "falling",
    "NMS_22": "daytime sleepiness", "NMS_23": "insomnia", "NMS_24": "vivid dreams",
    "NMS_25": "acting out dreams", "NMS_26": "restless legs", "NMS_27": "leg swelling",
    "NMS_28": "excessive sweating", "NMS_29": "double vision", "NMS_30": "delusions",
}
GROUP_MAP = {"Parkinson's": "PD", "Healthy": "HC"}
TASKS = {"PD_vs_HC": ("PD", "HC"), "PD_vs_DD": ("PD", "DD")}
VERSIONS = {"A": "clinical+movement", "B": "clinical+pca"}
VERSION_LABEL = {"clinical+movement": "A · clinical + movement features",
                 "clinical+pca": "B · clinical + spectrum PCA"}


def _ids(df):
    df["id"] = df["id"].astype(str).str.zfill(3)
    return df.set_index("id")


def encode_clinical(df: pd.DataFrame) -> pd.DataFrame:
    """Raw clinical columns (text / bool) -> numeric matrix with CLIN_COLS."""
    out = pd.DataFrame(index=df.index)
    out["age"] = pd.to_numeric(df["age"], errors="coerce").astype(float)
    out["gender"] = (df["gender"].astype(str).str.lower() == "male").astype(int)
    out["handedness"] = (df["handedness"].astype(str).str.lower() == "right").astype(int)
    for c in CLIN_COLS[3:]:
        v = df[c]
        if v.dtype == object:
            v = v.map({"True": 1.0, "False": 0.0, True: 1.0, False: 0.0})
        out[c] = v.astype(float)
    return out[CLIN_COLS]


@lru_cache(None)
def load_meta() -> pd.DataFrame:
    cl = _ids(pd.read_csv(DATA / "questionnaire/pads_clinical_cleaned.csv", dtype={"id": str}))
    meta = cl[["condition", "age", "gender"]].copy()
    meta["group"] = meta["condition"].map(GROUP_MAP).fillna("DD")
    folds = _ids(pd.read_csv(DATA / "folds.csv", dtype={"id": str}))
    meta["fold"] = folds.loc[meta.index, "fold"].astype(int)
    return meta.sort_index()


@lru_cache(None)
def load_clinical_raw() -> pd.DataFrame:
    return _ids(pd.read_csv(DATA / "questionnaire/pads_clinical_cleaned.csv", dtype={"id": str})).sort_index()


@lru_cache(None)
def load_clinical() -> pd.DataFrame:
    return encode_clinical(load_clinical_raw())


@lru_cache(None)
def load_movement() -> pd.DataFrame:
    return _ids(pd.read_csv(DATA / "timeseries/pads_movement_features.csv", dtype={"id": str})).sort_index()


@lru_cache(None)
def load_pca() -> pd.DataFrame:
    return _ids(pd.read_csv(DATA / "timeseries/pads_spectrum_pca.csv", dtype={"id": str})).sort_index()


@lru_cache(None)
def load_nms_questions() -> dict:
    q = pd.read_csv(DATA / "questionnaire/pads_nms_questions.csv")
    return dict(zip(q["Feature"], q["Question"]))


@lru_cache(None)
def load_log_spectrum():
    """(ids, X 469 x 8400) built by src/build_log_spectrum.py"""
    z = np.load(DATA / "timeseries/pads_log_spectrum.npz")
    return [str(i) for i in z["ids"]], z["X"]


@lru_cache(None)
def spectrum_pca_model():
    """(scaler, pca) that reproduce pads_spectrum_pca.csv exactly (signs aligned). Cached on disk."""
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    path = DATA / "timeseries/spectrum_pca_model.joblib"
    if path.exists():
        return joblib.load(path)
    ids, X = load_log_spectrum()
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=42).fit(scaler.transform(X))
    Z, ref = pca.transform(scaler.transform(X)), load_pca().loc[ids].values
    sign = np.sign([np.corrcoef(Z[:, k], ref[:, k])[0, 1] for k in range(50)])
    pca.components_ *= sign[:, None]
    joblib.dump((scaler, pca), path)
    return scaler, pca


def feature_table(name: str) -> pd.DataFrame:
    """All 469 patients for one input name."""
    clin, ids = load_clinical(), load_meta().index
    if name == "clinical":
        return clin.loc[ids]
    if name == "movement":
        return load_movement().loc[ids]
    if name == "spectrum_pca":
        return load_pca().loc[ids]
    if name == "clinical+movement":
        return clin.loc[ids].join(load_movement().loc[ids])
    if name == "clinical+pca":
        return clin.loc[ids].join(load_pca().loc[ids])
    raise ValueError(name)


def view_columns(name: str):
    """(questionnaire view, smartwatch view) column lists — used by co-training."""
    X = feature_table(name)
    clin = [c for c in X.columns if c in CLIN_COLS]
    watch = [c for c in X.columns if c not in CLIN_COLS]
    return clin, watch


def get_task(name: str, task: str = "PD_vs_HC"):
    """X (DataFrame), y (0/1 array, 1 = PD), fold array — patients of the task only."""
    pos, neg = TASKS[task]
    meta = load_meta()
    m = meta["group"].isin([pos, neg])
    X = feature_table(name).loc[meta.index[m]]
    y = (meta.loc[m, "group"] == pos).astype(int).values
    folds = meta.loc[m, "fold"].values
    return X, y, folds
