from .data import load_data

FEATURE_NAMES = load_data().columns[:-1].tolist()
TARGET_NAME = "target"


def get_features_and_target(df=None):
    """Split the dataset into measurements and the binary target."""
    if df is None:
        df = load_data()
    return df[FEATURE_NAMES], df[TARGET_NAME]