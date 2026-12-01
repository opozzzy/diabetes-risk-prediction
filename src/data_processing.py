"""Loading, cleaning, feature engineering and splitting of the CDC Diabetes Health Indicators data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "cdc_diabetes_health_indicators.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

TARGET = "Diabetes_binary"
RANDOM_STATE = 42
BMI_CAP = 60


def load_raw():
    """Read the raw data, downloading it from UCI the first time."""
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(RAW_PATH, index=False)
    return pd.read_csv(RAW_PATH)


def clean(df):
    """Drop the row index column and cap extreme BMI values."""
    df = df.drop(columns="ID")
    df["BMI"] = df["BMI"].clip(upper=BMI_CAP)
    return df


def add_features(df):
    df = df.copy()
    # WHO groups: 0 underweight, 1 normal, 2 overweight, 3 obese
    df["BMI_cat"] = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3], right=False).astype(int)
    df["RiskCount"] = df[["HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke"]].sum(axis=1)
    df["UnhealthyDays"] = (df["MentHlth"] + df["PhysHlth"]).clip(upper=30)
    return df


def split(df, test_size=0.2):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def save_splits(X_train, X_test, y_train, y_test):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(PROCESSED_DIR / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(PROCESSED_DIR / "test.csv", index=False)


def load_splits():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    return (train.drop(columns=TARGET), test.drop(columns=TARGET), train[TARGET], test[TARGET])
