import joblib
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_saved_model(model_path, X, y):
    """Print and return the confusion matrix and classification report."""
    model = joblib.load(model_path)
    predictions = model.predict(X)
    matrix = confusion_matrix(y, predictions)
    report = classification_report(y, predictions, target_names=["malignant", "benign"])
    print("Confusion matrix:\n", matrix)
    print("Classification report:\n", report)
    return matrix, report