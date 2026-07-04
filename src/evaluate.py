import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from src import config

def optimize_threshold_for_recall(y_true, y_pred, target_recall=0.9):
    """ Finds threshold for a target recall """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)

    valid_idxs = np.where(recalls[:-1] >= target_recall)[0]
    if len(valid_idxs) == 0:
        return 0.0
    else:
        return thresholds[valid_idxs[-1]]

def run_evaluation():
    """ Evaluates models on test set and ranks them based on precision """
    X = pd.read_csv(config.ARTIFACT_DATA_DIR / "X_test.csv")
    y = pd.read_csv(config.ARTIFACT_DATA_DIR / "y_test.csv").squeeze()

    preprocessor = joblib.load(config.ARTIFACT_PREPROCESSOR_DIR / "preprocessor.joblib")
    X_prepared = preprocessor.transform(X)

    model_files = list(config.ARTIFACT_MODELS_DIR.glob('*.joblib'))

    models_scores = {}
    for model_file in model_files:
        print(f'Evaluating {model_file.stem} ..')
        
        model = joblib.load(model_file)
        if hasattr(model, 'predict_proba'):
            y_pred = model.predict_proba(X_prepared)[:, 1]
        else:
            raw_scores = model.decision_function(X_prepared)
            inverted_scores = -raw_scores
            y_pred = (inverted_scores - inverted_scores.min()) / (inverted_scores.max() - inverted_scores.min())

        best_threshold = optimize_threshold_for_recall(y, y_pred)
        y_pred_optimal = (y_pred >= best_threshold).astype(int)

        precision = precision_score(y, y_pred_optimal)
        recall =  recall_score(y, y_pred_optimal)

        models_scores[model_file.stem] = { 
            "recall": round(recall * 100, 2), 
            "precision": round(precision * 100, 2),
            "threshold": round(best_threshold, 4)
        }

    return sorted(
        models_scores.items(),
        key=lambda item: item[1]['precision'],
        reverse=True
    )

if __name__ == '__main__':
    results = run_evaluation()

    print("\n--- FINAL AUTO-ML LEADERBOARD ---")
    for rank, (model_name, metrics) in enumerate(results, 1):
        print(f"Rank {rank}: {model_name.upper()}")
        print(f"  -> Recall:    {metrics['recall']}%")
        print(f"  -> Precision: {metrics['precision']}%")
        print(f"  -> Operational Threshold: {metrics['threshold']}\n")