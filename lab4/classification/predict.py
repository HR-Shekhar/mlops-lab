import argparse

import joblib
import pandas as pd

from .features import FEATURE_NAMES
from .validate import is_valid_measurement_row


def predict_row(measurements, model_path="breast_cancer_model.joblib"):
    if not is_valid_measurement_row(measurements):
        raise ValueError("Invalid breast-cancer measurement row")
    model = joblib.load(model_path)
    row = pd.DataFrame([measurements], columns=FEATURE_NAMES)
    prediction = int(model.predict(row)[0])
    confidence = float(model.predict_proba(row).max())
    label = "malignant" if prediction == 0 else "benign"
    return label, confidence


def main():
    parser = argparse.ArgumentParser(description="Predict breast-cancer diagnosis.")
    parser.add_argument("values", nargs=len(FEATURE_NAMES), type=float)
    args = parser.parse_args()
    measurements = dict(zip(FEATURE_NAMES, args.values))
    label, confidence = predict_row(measurements)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.1%}")


if __name__ == "__main__":
    main()