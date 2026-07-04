from sklearn.metrics import precision_recall_curve, recall_score, make_scorer, f1_score, average_precision_score
import numpy as np


def save_csv_artifact(dir_path, **files):
    """ Saves files as csv artifacts """
    for file in files.keys():
        files[file].to_csv(dir_path / f"{file}.csv", index=False)

def iso_forest_recall(y_true, y_pred_raw):
    """ Calculates recall of isolation forest """
    y_pred_mapped = (y_pred_raw == -1).astype(int)
    return recall_score(y_true, y_pred_mapped)

def iso_forest_recall_scorer():
    """ Creates a recall scorer for isolation forest """
    return make_scorer(iso_forest_recall)

def iso_forest_f1(y_true, y_pred_raw):
    """ Calculates f1 score of isolation forest """
    y_pred_mapped = (y_pred_raw == -1).astype(int)
    return f1_score(y_true, y_pred_mapped)

def iso_forest_f1_scorer():
    """ Creates an f1 scorer for isolation forest """
    return make_scorer(iso_forest_f1)

def iso_forest_AP(y_true, y_pred_raw):
    """ Calculates average precision of isolation forest """
    y_pred_mapped = (y_pred_raw == -1).astype(int)
    return average_precision_score(y_true, y_pred_mapped)

def iso_forest_AP_scorer():
    """ Creates an average precision scorer for isolation forest """
    return make_scorer(iso_forest_AP)

def precision_at_target_recall(y_true, y_proba, target_recall=0.9):
    """ Finds precision at a target recall """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    idx = np.where(recalls >= target_recall)[0][-1]

    return precisions[idx]

def custom_scorer():
    """ Creates a custom scorer for optimizing precision at a target recall """
    return make_scorer(
        score_func=precision_at_target_recall,
        response_method='predict_proba'
    )

def iso_precision_at_target_recall(y_true, y_pred_raw):
    """ Finds precision at a target recall for isolation forest """
    y_pred_mapped = (y_pred_raw == -1).astype(int)
    return precision_at_target_recall(y_true, y_pred_mapped)

def iso_custom_scorer():
    """ Creates a custom scorer for isolation forest """
    return make_scorer(iso_precision_at_target_recall)