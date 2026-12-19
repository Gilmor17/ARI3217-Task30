import numpy as np


def check_split(label, y, train_d, test_d):
    """Trap 1: no attack label may appear on both training and test days."""
    both = set(label[train_d & (y == 1)]) & set(label[test_d & (y == 1)])
    if both:
        raise ValueError(f"Attack labels on both train and test days: {sorted(both)}")


def check_model_input(X, features, capture_features):
    """Trap 3 and quirk 3: no capture feature and no infinity may reach the model."""
    leaked = set(features) & set(capture_features)
    if leaked:
        raise ValueError(f"Capture features reach the model: {sorted(leaked)}")
    if np.isinf(X[features].to_numpy(dtype="float64")).any():
        raise ValueError("Infinite values reach the model")
