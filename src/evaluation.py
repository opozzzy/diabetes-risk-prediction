"""Metrics for the diabetic class (label 1)."""
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    }


def fit_and_evaluate(models, X_train, y_train, X_test, y_test):
    """Fit every model, time the training and return a results table."""
    rows = {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start
        rows[name] = {**evaluate(model, X_test, y_test), "Train time (s)": train_time}
    return pd.DataFrame(rows).T
