import os
from pathlib import Path

# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path containing maintenance data files
DATA_PATH = BASE_DIR / "dataset" / "predictive_maintenance.csv"

# Directory containing all project artifacts for conclusion
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Artifacts directory for user testing
NEW_ARTIFACTS_DIR = BASE_DIR / "new_artifacts"

# Transformed dataset
ARTIFACT_DATA_DIR = ARTIFACTS_DIR / "data"

# Preprocessor pipeline
ARTIFACT_PREPROCESSOR_DIR = ARTIFACTS_DIR / "preprocessing"

# Fine-tuned models
ARTIFACT_MODELS_DIR = ARTIFACTS_DIR / "models"


# Common variables
RANDOM_STATE = 3407
CV = 5
TEST_SIZE = 0.2
DROP_LOW_IMPORTANCE = False

# Models hyperparamaters grids
PARAMS_GRID = {
    'rf': {
        'n_estimators': [100, 150, 200],
        'max_depth': [6, 8, 10],
        'min_samples_split': [2, 5, 10]
    },
    'xgb': {
        'n_estimators': [1000],
        'learning_rate': [0.2, 0.1, 0.01],
        'max_depth': [3, 4, 5],
        'scale_pos_weight': [17, 18, 19]
    },
    'lr': {
        'solver': ['saga', 'lbfgs'],
        'C': [0.01, 0.1, 1, 10, 100]
    },
    'etrees': {
        'n_estimators': [100, 150, 200],
        'max_depth': [6, 8, 10],
        'min_samples_split': [2, 5, 10]
    },
    'stack': {
        'final_estimator__C': [0.01, 0.1, 1, 10, 100]
    },
    'pca_iso_forest': {
        'iforest__n_estimators': [100, 150, 200],
        'iforest__contamination': [0.01, 0.03, 0.05]
    }
}