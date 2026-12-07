# Mini-Project-ML — organized view

A **copy** of the repo files sorted by data source. The original repo files are unchanged.
`INDEX.csv` maps every file here to its original path in the repo.

Built from branch `feature/clinical` (which also contains the files of `features-extraction` and `pca`),
plus the local time-series notebook and intermediate tables that were never pushed.

```
organized/
├── data/
│   ├── questionnaire/   patients + questionnaire tables (raw → cleaned → features → classification)
│   ├── timeseries/      smartwatch features (hand-crafted + spectrum PCA)
│   └── combined/        (empty: the combined table is built inside the notebooks)
├── work/
│   ├── questionnaire/   notebooks/ + results/   clinical-only work
│   ├── timeseries/      results/                movement-only results
│   └── combined/        notebooks/ + results/   clinical + movement, and semi-supervised
└── _project/            environment test notebook, requirements.txt
```

## Raw PADS data (not copied)

The raw dataset stays in the repo root: `movement/` (time series), `patients/` and `questionnaire/` (JSON).

## data/

| File | Content |
|---|---|
| questionnaire/pads_clinical_raw.csv | Patients + questionnaire merged from the JSON files |
| questionnaire/pads_clinical_cleaned.csv | Cleaned version |
| questionnaire/pads_clinical_features.csv | Selected clinical features |
| questionnaire/pads_clinical_classification.csv | Final table for PD vs HC: id, age, gender, handedness, appearance_in_kinship, NMS_01–30, condition, target |
| questionnaire/pads_nms_questions.csv | Text of the 30 NMS questions |
| timeseries/pads_movement_features.csv | 469 × 1177: hand-crafted features (acc_mag, gyr_mag; 14 tasks × 2 wrists × 17) + left/right asymmetry |
| timeseries/pads_spectrum_pca.csv | 469 × 51: 50 PCA components of the log Welch spectrum (6 axes, 0.5–20 Hz) |
| timeseries/pads_features_long.csv | 26,264 rows: one per patient × task × wrist × channel (for exploration) |
| timeseries/pads_features_wide.csv | 469 × 953: hand-crafted features only (no asymmetry) |
| timeseries/pads_asymmetry.csv | 469 × 225: left/right asymmetry features |
| questionnaire/pads_patients_questionnaire.csv | Patients + questionnaire table built in the time-series notebook (q_01–q_30) |
| questionnaire/pads_question_dictionary.csv | Question code → text |

## work/

| Folder | Notebooks | What they do |
|---|---|---|
| questionnaire | 01_clinical_data_understanding | Reads patient/questionnaire JSON |
| | clinical_preprocessing | Builds and cleans the clinical table |
| | clinical_feature_selection | Chooses clinical features |
| | clinical_clustering_experiments | Unsupervised: DBSCAN, Agglomerative, co-association matrix |
| timeseries | timeseries_preprocessing_and_features | Raw signals → cut 0.5 s, resample 100 Hz, 9.6 s segments, magnitude, band-pass 0.5–20 Hz → 17 features per signal, PD vs HC Mann-Whitney ranking, wide table + asymmetry |
| timeseries | spectrum_pca_experiment | PCA on raw signals vs band-pass vs log spectrum; builds `pads_spectrum_pca.csv` |
| combined | **cv_threshold_evaluation** | **Reference evaluation**: same 5 folds (`data/folds.csv`) for every input, PD vs HC and PD vs DD, threshold tuned on training folds only |
| combined | clinical_binary_classification | PD vs HC with clinical, movement and combined inputs (80/20 split + GridSearchCV) |
| | clinical_movement_combined_comparison | Compares the 3 result tables |
| | semi_supervised_classification | Label Propagation (kNN / RBF) on clinical + movement, labeled-ratio and seed-stability tests |
| | semi_supervised_pca_comparison | Label Propagation on clinical, spectrum PCA, and clinical + PCA |

`results/` folders hold the CSV/JSON/PNG outputs of these notebooks.
Files `pads_logistic_regression_* / pads_random_forest_* / pads_svm_grid_search_details.csv` (no prefix) belong to the clinical experiment.

## Main results (5-fold CV, balanced accuracy, best model per input, tuned threshold)

| Input | PD vs HC | PD vs DD |
|---|---|---|
| clinical + spectrum PCA | **0.915 ± 0.042** (RF) | **0.743 ± 0.037** (SVM) |
| clinical + movement | 0.895 ± 0.070 (RF) | 0.680 ± 0.075 (LogReg) |
| clinical | 0.882 ± 0.030 (SVM) | 0.705 ± 0.034 (RF) |
| movement (hand-crafted) | 0.835 ± 0.066 (RF) | 0.659 ± 0.049 (RF) |
| spectrum PCA | 0.791 ± 0.076 (RF) | 0.667 ± 0.036 (RF) |
| PADS paper (smartwatch / questionnaire / combined) | 0.790 / 0.898 / 0.912 | 0.692 / 0.678 / 0.724 |

Full table: `work/combined/results/cv_results_summary.csv`. Use `data/folds.csv` in every new experiment.

## Note

The notebooks use paths relative to the original repo (`../../features/...`).
Run them from the original repo, not from this folder.
