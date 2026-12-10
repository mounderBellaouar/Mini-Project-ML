"""Raw smartwatch recording -> movement features (1064) and log spectrum (8400).

Same steps as work/timeseries/notebooks/timeseries_preprocessing_and_features.ipynb
and spectrum_pca_experiment.ipynb:
  cut first 0.5 s -> resample to exactly 100 Hz -> 9.6 s segments (2 for the 20 s tasks)
  -> magnitude -> band-pass 0.5–20 Hz -> 17 features on acc_mag / gyr_mag  (+ left/right asymmetry)
  -> log Welch spectrum of the 6 filtered axes (0.5–20 Hz, 50 bins)
"""
import io
import re

import numpy as np
import pandas as pd
from scipy import signal, stats

FS, CUT, SEG, L = 100, 50, 1024, 960
COLS = ["Time", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
AXES = COLS[1:]
SIG_COLS = AXES + ["acc_mag", "gyr_mag"]
CHANNELS = ["acc_mag", "gyr_mag"]
RAW_TASKS = ["CrossArms", "DrinkGlas", "Entrainment", "HoldWeight", "LiftHold", "PointFinger",
             "Relaxed", "RelaxedTask", "StretchHold", "TouchIndex", "TouchNose"]
TASKS = ["CrossArms", "DrinkGlas", "Entrainment1", "Entrainment2", "HoldWeight",
         "LiftHold", "PointFinger", "Relaxed1", "Relaxed2", "RelaxedTask1",
         "RelaxedTask2", "StretchHold", "TouchIndex", "TouchNose"]
WRISTS = ["LeftWrist", "RightWrist"]
FEATS = ["std", "rms", "range", "skew", "kurt", "zcr", "jerk_rms", "dom_freq", "pow_0_3", "pow_3_7",
         "pow_4_6", "pow_7_12", "spec_ent", "ac_peak", "log_abs_4_6", "log_abs_7_12", "log_rms"]
B, A = signal.butter(4, [0.5, 20], btype="band", fs=FS)
_f, _ = signal.welch(np.zeros(L), fs=FS, nperseg=256)
F_KEEP = (_f >= 0.5) & (_f <= 20)
FREQS = _f[F_KEEP]                     # 50 frequencies
N_F = int(F_KEEP.sum())
SBLOCK = len(AXES) * N_F               # 300 spectrum values per (task, wrist)
FILE_RE = re.compile(r"(?:(\d+)_)?([A-Za-z]+)_(LeftWrist|RightWrist)\.txt$")


# ---------------------------------------------------------------- preprocessing
def read_recording(src) -> pd.DataFrame:
    """src: path, bytes or text of one raw recording file."""
    if isinstance(src, (bytes, bytearray)):
        src = io.StringIO(src.decode("utf-8", errors="ignore"))
    return pd.read_csv(src, header=None, names=COLS)


def resample(df, fs=FS):
    t = df["Time"].values
    keep = np.r_[True, np.diff(t) > 0]
    df, t = df[keep], t[keep]
    n = int((t[-1] - t[0]) * fs) + 1
    t_new = t[0] + np.arange(n) / fs
    return np.column_stack([np.interp(t_new, t, df[c].values) for c in AXES])


def segments(raw: pd.DataFrame, task: str):
    """raw recording -> {task_name: filtered (960, 8) array}"""
    x = resample(raw.iloc[CUT:].reset_index(drop=True))
    long = len(raw) >= 2 * SEG
    segs = [x[:L], x[L:2 * L]] if long else [x[:L]]
    out = {}
    for i, s in enumerate(segs, start=1):
        if len(s) < L:
            continue
        mag = np.column_stack([np.linalg.norm(s[:, :3], axis=1), np.linalg.norm(s[:, 3:], axis=1)])
        full = np.column_stack([s, mag])
        out[f"{task}{i}" if long else task] = signal.filtfilt(B, A, full, axis=0)
    return out


# ---------------------------------------------------------------- features
def features(x, fs=FS):
    x = np.asarray(x, dtype=float)
    f, p = signal.welch(x, fs=fs, nperseg=256)
    total = p.sum() + 1e-12
    band = lambda lo, hi: p[(f >= lo) & (f < hi)].sum() / total
    pn = p / total
    xc = x - x.mean()
    ac = np.correlate(xc, xc, mode="full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-12)
    return {
        "std": x.std(), "rms": np.sqrt(np.mean(x ** 2)), "range": np.ptp(x),
        "skew": stats.skew(x), "kurt": stats.kurtosis(x),
        "zcr": np.mean(np.diff(np.sign(x)) != 0),
        "jerk_rms": np.sqrt(np.mean(np.diff(x) ** 2)) * fs,
        "dom_freq": f[p.argmax()],
        "pow_0_3": band(0.5, 3), "pow_3_7": band(3, 7), "pow_4_6": band(4, 6), "pow_7_12": band(7, 12),
        "spec_ent": -(pn * np.log2(pn + 1e-12)).sum(),
        "ac_peak": ac[int(fs / 12):fs].max(),
        "log_abs_4_6": np.log10(p[(f >= 4) & (f < 6)].sum() * (f[1] - f[0]) + 1e-12),
        "log_abs_7_12": np.log10(p[(f >= 7) & (f < 12)].sum() * (f[1] - f[0]) + 1e-12),
        "log_rms": np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12),
    }


def log_spectrum(seg):
    """filtered (960, 8) segment -> 300 values (6 axes x 50 freqs, axis-major)."""
    _, p = signal.welch(seg[:, :6], fs=FS, nperseg=256, axis=0)
    return np.log10(p[F_KEEP] + 1e-12).T.ravel()


def parse_files(files: dict):
    """files: {filename: bytes} for one patient -> {(task, wrist): filtered segment}"""
    segs = {}
    for name, content in files.items():
        m = FILE_RE.search(name.replace("\\", "/").split("/")[-1])
        if not m or m.group(2) not in RAW_TASKS:
            continue
        raw = read_recording(content)
        for tname, s in segments(raw, m.group(2)).items():
            segs[(tname, m.group(3))] = s
    return segs


def patient_features(segs: dict, columns) -> pd.Series:
    """segs from parse_files -> movement feature row in the order of `columns`."""
    row = {}
    for (task, wrist), s in segs.items():
        for ch in CHANNELS:
            for k, v in features(s[:, SIG_COLS.index(ch)]).items():
                row[f"{task}_{wrist}_{ch}_{k}"] = v
    for t in TASKS:
        for c in CHANNELS:
            for f in ["rms", "jerk_rms"]:
                l, r = row.get(f"{t}_LeftWrist_{c}_{f}"), row.get(f"{t}_RightWrist_{c}_{f}")
                if l is not None and r is not None:
                    row[f"asym_{t}_{c}_{f}"] = abs(l - r) / (l + r + 1e-12)
            for f in ["log_abs_4_6", "log_abs_7_12"]:
                l, r = row.get(f"{t}_LeftWrist_{c}_{f}"), row.get(f"{t}_RightWrist_{c}_{f}")
                if l is not None and r is not None:
                    row[f"asym_{t}_{c}_{f}"] = abs(l - r)
    return pd.Series(row).reindex(columns).astype(float)


def patient_spectrum(segs: dict):
    """segs -> 8400-value log spectrum (28 blocks of 300); missing blocks are NaN."""
    x = np.full(len(TASKS) * len(WRISTS) * SBLOCK, np.nan, dtype=float)
    for (task, wrist), s in segs.items():
        b = TASKS.index(task) * len(WRISTS) + WRISTS.index(wrist)
        x[b * SBLOCK:(b + 1) * SBLOCK] = log_spectrum(s)
    return x


def instance_features(segs: dict) -> pd.DataFrame:
    """One row per (task, wrist) instance with 34 features (17 x acc_mag/gyr_mag) — used by MIL."""
    rows = []
    for (task, wrist), s in segs.items():
        r = {"task": task, "wrist": wrist}
        for ch in CHANNELS:
            for k, v in features(s[:, SIG_COLS.index(ch)]).items():
                r[f"{ch}_{k}"] = v
        rows.append(r)
    return pd.DataFrame(rows)
