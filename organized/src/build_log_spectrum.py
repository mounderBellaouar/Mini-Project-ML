"""Rebuild the 469 x 8400 log-Welch spectrum from the raw PADS files and check the PCA.

Output: data/timeseries/pads_log_spectrum.npz  (ids, X)
The spectrum PCA in pads_spectrum_pca.csv was fitted on this matrix (StandardScaler + PCA(50)).
Run:  python src/build_log_spectrum.py      (about 3 minutes)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from pads import data, paths, timeseries as ts  # noqa: E402

ids = list(data.load_meta().index)
X = np.zeros((len(ids), len(ts.TASKS) * len(ts.WRISTS) * ts.SBLOCK), dtype=np.float32)
t0 = time.time()
for i, pid in enumerate(ids):
    files = {p.name: p.read_bytes() for p in paths.TS_DIR.glob(f"{pid}_*.txt")}
    X[i] = ts.patient_spectrum(ts.parse_files(files))
    if i % 50 == 0:
        print(f"{i}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)

assert not np.isnan(X).any(), "missing blocks"
out = paths.DATA / "timeseries" / "pads_log_spectrum.npz"
np.savez_compressed(out, ids=np.array(ids), X=X)
print("saved", out, X.shape)

# check: the same PCA reproduces pads_spectrum_pca.csv (up to the sign of each component)
Z = PCA(n_components=50, svd_solver="randomized", random_state=42).fit_transform(
    StandardScaler().fit_transform(X))
ref = data.load_pca().loc[ids].values
corr = [abs(np.corrcoef(Z[:, k], ref[:, k])[0, 1]) for k in range(50)]
print("PC correlation with saved table: min %.4f, first 10 %s" % (min(corr), np.round(corr[:10], 4)))
