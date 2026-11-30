from sklearn.datasets import load_breast_cancer


def load_data():
    """Return the breast-cancer measurements as a pandas-compatible dataset."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.frame