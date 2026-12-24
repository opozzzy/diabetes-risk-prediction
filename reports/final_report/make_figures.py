"""Column-width figures for the final report. Run from the Project folder."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (RocCurveDisplay, average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data_processing import RANDOM_STATE, TARGET, load_splits
from src.evaluation import best_threshold
from src.models import tuned_models

OUT = Path(__file__).resolve().parent / "figures"
BLUE, LIGHT, RED, GREEN, GREY = "#1F4E79", "#9DB7D5", "#C0392B", "#2E8B57", "#7F7F7F"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.grid": True, "grid.color": "#E3E3E3",
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3})


def save(name):
    plt.tight_layout(pad=0.4)
    plt.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close()


def pipeline():
    steps = ["Raw survey data\n253,680 rows, 21 features", "Cleaning and 3 new features\n24 features",
             "Stratified 80/20 split\n202,944 train / 50,736 test", "5-fold grid search on train\nscore: ROC-AUC",
             "Threshold from out-of-fold\nprobabilities, score: F2", "Evaluation on the test set"]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.axis("off")
    pos = [(0, 2), (1, 2), (1, 1), (0, 1), (0, 0), (1, 0)]
    for (x, y), s in zip(pos, steps):
        ax.text(x, y, s, ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.45", fc="#EEF3F9", ec=BLUE, lw=0.8))
    arrow = dict(arrowstyle="->", color=BLUE, lw=1)
    for a, b in [((0.42, 2), (0.56, 2)), ((1, 1.7), (1, 1.3)), ((0.56, 1), (0.42, 1)), ((0, 0.7), (0, 0.3)), ((0.42, 0), (0.6, 0))]:
        ax.annotate("", xy=b, xytext=a, arrowprops=arrow)
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(-0.4, 2.4)
    save("pipeline.png")


X_train, X_test, y_train, y_test = load_splits()
full = pd.concat([X_train.assign(**{TARGET: y_train}), X_test.assign(**{TARGET: y_test})])
pipeline()

cols = {"HeartDiseaseorAttack": "Heart disease", "Stroke": "Stroke", "DiffWalk": "Difficulty walking", "HighBP": "High blood pressure",
        "HighChol": "High cholesterol", "Smoker": "Smoker", "Veggies": "Eats vegetables", "Fruits": "Eats fruit",
        "PhysActivity": "Physically active", "HvyAlcoholConsump": "Heavy alcohol use"}
rate = pd.DataFrame({label: full.groupby(c)[TARGET].mean() * 100 for c, label in cols.items()}).T[::-1]
y = np.arange(len(rate))
plt.figure(figsize=(3.45, 2.8))
plt.barh(y - 0.2, rate[0], 0.38, color=LIGHT, label="No")
plt.barh(y + 0.2, rate[1], 0.38, color=BLUE, label="Yes")
plt.yticks(y, rate.index)
plt.xlabel("Diabetes/prediabetes rate (%)")
plt.grid(axis="y", visible=False)
plt.legend(loc="lower right")
save("factors.png")

fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.8))
for ax, (c, label) in zip(axes.flat, {"GenHlth": "General health (1 best, 5 worst)", "Age": "Age group (1 to 13)",
                                      "Income": "Income group (1 to 8)", "RiskCount": "RiskCount"}.items()):
    r = full.groupby(c)[TARGET].mean() * 100
    ax.plot(r.index, r.values, marker="o", markersize=3, color=BLUE)
    ax.set_xlabel(label)
    ax.set_ylim(0, 50)
axes[0, 0].set_ylabel("Rate (%)")
axes[1, 0].set_ylabel("Rate (%)")
save("ordinal.png")

models = tuned_models()
tree = models["Decision Tree"].fit(X_train, y_train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof = cross_val_predict(models["Decision Tree"], X_train, y_train, cv=skf, method="predict_proba")[:, 1]
t, _ = best_threshold(y_train, oof)
p, r, thr = precision_recall_curve(y_train, oof)
f2 = 5 * p * r / np.maximum(4 * p + r, 1e-12)
plt.figure(figsize=(3.45, 2.2))
plt.plot(thr, p[:-1], color=BLUE, label="Precision")
plt.plot(thr, r[:-1], color=RED, label="Recall")
plt.plot(thr, f2[:-1], color=GREEN, label="F2")
plt.axvline(t, color="k", ls="--", lw=1, label=f"Chosen ({t:.3f})")
plt.xlabel("Decision threshold")
plt.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, columnspacing=0.9, handlelength=1.4, frameon=False)
save("threshold.png")

X_knn, _, y_knn, _ = train_test_split(X_train, y_train, train_size=30000, stratify=y_train, random_state=RANDOM_STATE)
fig, ax = plt.subplots(figsize=(3.45, 2.3))
for (name, m), c, ls in zip(models.items(), [BLUE, GREEN, RED, GREY], ["-", "--", "-.", ":"]):
    if name != "Decision Tree":
        m.fit(*((X_knn, y_knn) if name == "k-NN" else (X_train, y_train)))
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax, curve_kwargs=dict(color=c, linestyle=ls))
ax.plot([0, 1], [0, 1], color="k", lw=0.6)
ax.set_aspect("auto")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(loc="lower right", fontsize=7.5)
save("roc.png")

proba = tree.predict_proba(X_test)[:, 1]
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75))
for ax, cut, title in zip(axes, [0.5, t], ["Threshold 0.5", f"Threshold {t:.3f}"]):
    cm = confusion_matrix(y_test, (proba >= cut).astype(int))
    print(title, cm.tolist())
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=50000)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > 25000 else "black")
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set_xlabel("Predicted")
    ax.set_title(title, fontsize=8)
    ax.grid(False)
axes[0].set_ylabel("True")
save("confusion.png")

imp = pd.Series(tree.feature_importances_, index=X_train.columns).sort_values().tail(8)
plt.figure(figsize=(3.45, 1.9))
plt.barh(imp.index, imp.values, color=BLUE)
plt.xlabel("Impurity-based importance")
plt.grid(axis="y", visible=False)
save("importance.png")

X_scaled = StandardScaler().fit_transform(X_train)
pca = PCA().fit(X_scaled)
ratio = pca.explained_variance_ratio_
plt.figure(figsize=(3.45, 2.0))
plt.bar(range(1, 25), ratio, color=LIGHT, label="Single component")
plt.plot(range(1, 25), ratio.cumsum(), marker="o", markersize=2.5, color=BLUE, label="Cumulative")
plt.axhline(0.9, color="k", ls="--", lw=0.8)
plt.xlabel("Number of components")
plt.ylabel("Explained variance ratio")
plt.legend(loc="center right")
save("pca_variance.png")

idx = np.random.RandomState(RANDOM_STATE).choice(len(X_scaled), 5000, replace=False)
Z, lab = pca.transform(X_scaled[idx])[:, :2], y_train.values[idx]
plt.figure(figsize=(3.45, 2.4))
plt.scatter(*Z.T, s=2, c=np.where(lab == 1, RED, LIGHT))
plt.scatter([], [], s=3, color=LIGHT, label="No diabetes")
plt.scatter([], [], s=3, color=RED, label="Diabetes/prediabetes")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend(loc="lower left", markerscale=2.5)
save("pca_2d.png")

top = ["GenHlth", "HighBP", "DiffWalk", "BMI", "HighChol", "Age", "HeartDiseaseorAttack", "PhysHlth", "Income", "Education", "PhysActivity"]
corr = full[[TARGET] + top].corr()
corr.index = corr.columns = ["Diabetes"] + [c.replace("HeartDiseaseorAttack", "HeartDisease") for c in top]
fig, ax = plt.subplots(figsize=(3.45, 3.1))
ax.imshow(corr, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=6,
                color="white" if abs(corr.iloc[i, j]) > 0.45 else "black")
ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
ax.grid(False)
save("correlation.png")

grid_path = ROOT / "reports" / "tree_grid.csv"
if not grid_path.exists():
    gs = GridSearchCV(tuned_models()["Decision Tree"], {"max_depth": [4, 6, 8, 10, 12], "min_samples_leaf": [1, 50, 200, 500]},
                      cv=skf, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    g = pd.DataFrame(gs.cv_results_)[["param_max_depth", "param_min_samples_leaf", "mean_test_score", "std_test_score"]]
    g.round(5).to_csv(grid_path, index=False)
g = pd.read_csv(grid_path)
print(g.pivot(index="param_max_depth", columns="param_min_samples_leaf", values="mean_test_score").round(4))
plt.figure(figsize=(3.45, 2.1))
for (leaf, d), c, m in zip(g.groupby("param_min_samples_leaf"), [RED, GREY, BLUE, GREEN], "osD^"):
    plt.plot(d["param_max_depth"], d["mean_test_score"], marker=m, markersize=3, color=c, label=str(leaf))
plt.xticks([4, 6, 8, 10, 12])
plt.xlabel("Maximum depth")
plt.ylabel("CV ROC-AUC")
plt.legend(title="Min. samples in leaf", ncol=2, loc="lower left")
save("tree_grid.png")

pred = (proba >= t).astype(int)
pr, rc, _ = precision_recall_curve(y_test, proba)
plt.figure(figsize=(3.45, 2.1))
plt.plot(rc, pr, color=BLUE, label=f"Decision tree (AP = {average_precision_score(y_test, proba):.2f})")
plt.axhline(y_test.mean(), color="k", ls="--", lw=0.8, label="Random (0.14)")
plt.plot(recall_score(y_test, pred), precision_score(y_test, pred), "o", color=RED, markersize=5, label=f"Threshold {t:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.ylim(0, 0.8)
plt.legend(loc="upper right")
save("pr.png")

rules = {"F1": best_threshold(y_train, oof, beta=1)[0], "F2": t, "recall 0.90": thr[r[:-1] >= 0.90].max()}
for name, cut in rules.items():
    q = proba >= cut
    cm = confusion_matrix(y_test, q)
    print(f"{name}: thr {cut:.3f} flagged {q.mean():.3f} recall {cm[1, 1] / cm[1].sum():.3f} precision {cm[1, 1] / q.sum():.3f} specificity {cm[0, 0] / cm[0].sum():.3f}")

T_ = tree.tree_
names = list(X_train.columns)
fig, ax = plt.subplots(figsize=(3.45, 2.3))
ax.axis("off")


def node(i, x, y, dx, depth):
    share, rate_ = T_.n_node_samples[i] / T_.n_node_samples[0], T_.value[i][0][1] / T_.value[i][0].sum()
    text = f"{share:.0%} of people\nrate {rate_:.1%}"
    if depth < 2:
        text = f"{names[T_.feature[i]]} \u2264 {T_.threshold[i]:g}?\n" + text
        for child, sx, lab_ in [(T_.children_left[i], -dx, "yes"), (T_.children_right[i], dx, "no")]:
            ax.plot([x, x + sx], [y, y - 1], color=GREY, lw=0.8, zorder=0)
            ax.text(x + sx * 0.62, y - 0.5, lab_, fontsize=7, ha="center", va="center", backgroundcolor="white")
            node(child, x + sx, y - 1, dx / 2, depth + 1)
    print(i, text.replace("\n", " | "))
    ax.text(x, y, text, ha="center", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.35", fc="#EEF3F9", ec=BLUE, lw=0.8))


node(0, 0, 2, 1, 0)
ax.set_xlim(-1.95, 1.95)
ax.set_ylim(-0.35, 2.35)
save("tree_top.png")

cal = pd.read_csv(ROOT / "reports" / "calibration.csv")
plt.figure(figsize=(3.45, 2.2))
plt.plot([0, 0.5], [0, 0.5], color="k", ls="--", lw=0.8, label="Perfect calibration")
plt.plot(cal["Predicted"], cal["Observed"], marker="o", markersize=3.5, color=BLUE, label="Decision tree")
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed diabetes rate")
plt.legend(loc="upper left")
save("calibration.png")
