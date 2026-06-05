from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def generate_dataset(name, random_state):
    datasets = {
        "moons": lambda: make_moons(n_samples=400, noise=0.15, random_state=random_state),
        "classification": lambda: make_classification(
            n_samples=200,
            n_features=5,
            n_redundant=2,
            random_state=random_state,
            n_informative=2,
            n_clusters_per_class=2,
            n_classes=2,
        ),
    }
    return datasets[name]()


def split_and_scale(X, y, random_state):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=random_state,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=random_state,
        stratify=y_temp,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return DatasetSplit(
        X_train,
        y_train.reshape(-1, 1).astype(float),
        X_val,
        y_val.reshape(-1, 1).astype(float),
        X_test,
        y_test.reshape(-1, 1).astype(float),
        scaler,
    )
