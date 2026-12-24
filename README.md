# DiaRisk: Predicting Diabetes Risk from Lifestyle and Health Indicators

ENG345 Machine Learning for Engineers, term project (individual).
Nisanur Öpöz, 220106006029.

The project predicts whether a person has prediabetes or diabetes from 21 survey answers about health and lifestyle
(BMI, blood pressure, cholesterol, physical activity, age, income and so on). It is a binary classification problem
with an imbalanced target (13.9% positive), so recall and ROC-AUC for the diabetic class are the main metrics.

## Data

CDC Diabetes Health Indicators, UCI Machine Learning Repository, https://doi.org/10.24432/C53919.
253,680 responses from the 2015 BRFSS survey, 21 features, target `Diabetes_binary`.

The data is not stored in this repository. `src/data_processing.load_raw()` downloads it from UCI into `data/raw/`
the first time it is called.

## Setup

Python 3.12 is used.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run the notebooks in order from the `notebooks` folder:

1. `01_exploration.ipynb` - data exploration and quality checks
2. `02_preprocessing.ipynb` - cleaning, new features, train/test split (writes `data/processed/`)
3. `03_modeling.ipynb` - baseline and first models, initial experiments
4. `04_tuning.ipynb` - grid search, threshold selection, saves the final model
5. `05_pca_final.ipynb` - PCA, duplicate check, final comparison
6. `06_final_model.ipynb` - feature importance, precision-recall curve, results by group
7. `07_stronger_models.ipynb` - logistic regression, random forest, gradient boosting, age thresholds, calibration

Figures are saved to `reports/figures/`. The figures of the final report are made with `python reports/final_report/make_figures.py`.

## Demo

The demo needs the final model from notebook 04.

```
python demo/demo.py            # three sample people
python demo/demo.py --ask      # answer the questions for a new person
python demo/demo.py --test 5   # random people from the test set
```

## Structure

```
data/raw, data/processed   downloaded and processed data (not tracked)
notebooks/                 exploration, preprocessing and modelling notebooks
src/                       data_processing.py, models.py, evaluation.py
models/saved_models/       final model from notebook 04 (not tracked)
reports/                   proposal, progress report, final report, figures
presentations/             final slides
demo/                      live demo script and sample people
```

## Results

Final model: decision tree (depth 8, min_samples_leaf 200, threshold 0.113).
Test set: recall 0.842, precision 0.272, F2 0.594, ROC-AUC 0.816.
Gradient boosting is slightly better (ROC-AUC 0.826), but the tree is kept because its rules can be explained.
