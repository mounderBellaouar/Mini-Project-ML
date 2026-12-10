"""Shared code for the PADS (Parkinson's Disease Smartwatch) project.

- pads.paths       folder locations
- pads.data        load clinical / movement / PCA tables, folds, the two combined versions
- pads.timeseries  raw smartwatch recording -> movement features and log spectrum
- pads.evaluation  metrics, threshold tuning, fold summaries
"""
from . import paths, data, evaluation  # noqa: F401
