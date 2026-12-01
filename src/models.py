"""Model definitions used in the experiments."""
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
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
