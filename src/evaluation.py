"""Metrics for the diabetic class (label 1)."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def evaluate(model, X_test, y_test, threshold=None):
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test) if threshold is None else (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "F2": fbeta_score(y_test, pred, beta=2),
        "ROC-AUC": roc_auc_score(y_test, proba),
    }


def best_threshold(y_true, proba, beta=2):
    """Threshold with the highest F-beta score. beta=2 counts recall twice as much as precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    fbeta = (1 + beta**2) * precision * recall / np.maximum(beta**2 * precision + recall, 1e-12)
    i = np.argmax(fbeta)
    return thresholds[i], fbeta[i]


def fit_and_evaluate(models, X_train, y_train, X_test, y_test):
    """Fit every model, time the training and return a results table."""
    rows = {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start
        rows[name] = {**evaluate(model, X_test, y_test), "Train time (s)": train_time}
    return pd.DataFrame(rows).T
