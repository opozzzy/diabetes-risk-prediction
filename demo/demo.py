"""Live demo: survey answers -> preprocessing -> diabetes risk.

python demo/demo.py                 three sample people
python demo/demo.py --ask           answer the main questions for a new person
python demo/demo.py --test 5        five random people from the test set, with the true label
"""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_processing import BMI_CAP, add_features, load_splits

MODEL_PATH = ROOT / "models" / "saved_models" / "final_model.joblib"
AGE_STARTS = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
QUESTIONS = [
    ("HighBP", "High blood pressure? (0/1)", 0, 1),
    ("HighChol", "High cholesterol? (0/1)", 0, 1),
    ("HeartDiseaseorAttack", "Heart disease or heart attack? (0/1)", 0, 1),
    ("Stroke", "Ever had a stroke? (0/1)", 0, 1),
    ("GenHlth", "General health, 1 = excellent, 5 = poor", 1, 5),
    ("BMI", "BMI", 12, 98),
    ("Age", "Age in years", 18, 110),
    ("PhysHlth", "Days of poor physical health in the last 30 days", 0, 30),
    ("DiffWalk", "Difficulty walking or climbing stairs? (0/1)", 0, 1),
]


def age_group(years):
    return sum(years >= start for start in AGE_STARTS)


def ask_person():
    """Ask the main questions. The other answers are filled with the training median."""
    person = load_splits()[0].median().to_dict()
    for column, question, low, high in QUESTIONS:
        while True:
            try:
                value = int(input(f"{question}: "))
            except ValueError:
                print("  Please enter a whole number.")
                continue
            if low <= value <= high:
                break
            print(f"  Please enter a value between {low} and {high}.")
        person[column] = age_group(value) if column == "Age" else value
    return pd.DataFrame([person], index=["New person"])


def prepare(people, columns):
    """Same steps as in training: cap BMI, add the new features, keep the column order."""
    people = people.copy()
    people["BMI"] = people["BMI"].clip(upper=BMI_CAP)
    return add_features(people)[columns].astype(float)


def plot(result, threshold):
    colors = ["#C0392B" if p >= threshold else "#2E8B57" for p in result["Risk"]]
    fig, ax = plt.subplots(figsize=(8, 1.5 + 0.6 * len(result)))
    bars = ax.barh(result.index.astype(str), result["Risk"], color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold {threshold:.3f}")
    ax.set(xlim=(0, 1), xlabel="Predicted risk", title="DiaRisk result")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    plt.tight_layout()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", action="store_true")
    parser.add_argument("--test", type=int, default=0)
    parser.add_argument("--save", help="save the plot to this file instead of showing it")
    args = parser.parse_args()

    saved = joblib.load(MODEL_PATH)
    model, threshold = saved["model"], saved["threshold"]
    columns = list(model.feature_names_in_)

    truth = None
    if args.ask:
        people = ask_person()
    elif args.test:
        _, X_test, _, y_test = load_splits()
        people = X_test.sample(args.test)
        truth = y_test.loc[people.index]
    else:
        people = pd.read_csv(ROOT / "demo" / "sample_people.csv", index_col="Name")

    X = prepare(people, columns)
    print("\n1) Answers and new features")
    print(X[["HighBP", "HighChol", "GenHlth", "BMI", "Age", "RiskCount", "BMI_cat", "UnhealthyDays"]].astype(int).to_string())

    risk = model.predict_proba(X)[:, 1]
    result = pd.DataFrame({"Risk": risk, "Advice": ["take a test" if r >= threshold else "low risk" for r in risk]}, index=people.index)
    if truth is not None:
        result["True label"] = truth.map({0: "no diabetes", 1: "diabetes"})
    print(f"\n2) Prediction (threshold {threshold:.3f})")
    print(result.round(3).to_string())
    print("\nThis is a screening result, not a diagnosis.")

    plot(result, threshold)
    if args.save:
        plt.savefig(args.save, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
