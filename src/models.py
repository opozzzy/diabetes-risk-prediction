"""Model definitions used in the experiments."""
from sklearn.dummy import DummyClassifier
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
