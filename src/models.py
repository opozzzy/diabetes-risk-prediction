"""Model definitions used in the experiments."""
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data_processing import RANDOM_STATE


def baseline_models():
    """Untuned models for the first comparison."""
    return {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree (depth=8)": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "Gaussian NB": GaussianNB(),
    }


def search_spaces():
    """Model and parameter grid for each GridSearchCV run."""
    return {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [4, 6, 8, 10, 12],
             "min_samples_leaf": [1, 50, 200, 500],
             "class_weight": [None, "balanced"]},
        ),
        "k-NN": (
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [31, 51, 101, 151, 201, 301],
             "kneighborsclassifier__weights": ["uniform", "distance"]},
        ),
        "Gaussian NB": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
        ),
        # after scaling, binarize=0 turns every feature into "above the training mean or not"
        "Bernoulli NB": (
            make_pipeline(StandardScaler(), BernoulliNB(binarize=0.0)),
            {"bernoullinb__alpha": [0.1, 1.0, 10.0]},
        ),
    }


def tuned_models():
    """Best parameters found by the grid search in notebook 04."""
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=200, random_state=RANDOM_STATE),
        "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=301)),
        "Gaussian NB": GaussianNB(var_smoothing=1e-3),
        "Bernoulli NB": make_pipeline(StandardScaler(), BernoulliNB(alpha=0.1, binarize=0.0)),
    }


def stronger_models():
    """Extra models compared with the final tree in notebook 07."""
    return {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.01, 0.1, 1.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, n_jobs=4, random_state=RANDOM_STATE),
            {"max_depth": [8, 12, 16],
             "min_samples_leaf": [20, 50]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"learning_rate": [0.05, 0.1],
             "max_iter": [100, 200],
             "max_leaf_nodes": [15, 31]},
        ),
    }


def with_pca(model, n_components):
    """Put scaling and PCA in front of a model. Both are refitted on the training folds."""
    return make_pipeline(StandardScaler(), PCA(n_components=n_components, random_state=RANDOM_STATE), clone(model))
