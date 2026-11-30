from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


MODEL_PATH = Path("breast_cancer_model.joblib")


def _candidates():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
    }


def train_and_save_model(X, y, model_path=MODEL_PATH):
    """Select the highest mean cross-validation accuracy and save that model."""
    candidates = _candidates()
    scores = {
        name: float(cross_val_score(model, X, y, cv=5, scoring="accuracy").mean())
        for name, model in candidates.items()
    }
    best_name = max(scores, key=scores.get)
    best_model = candidates[best_name]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    best_model.fit(X_train, y_train)
    test_accuracy = float(best_model.score(X_test, y_test))
    joblib.dump(best_model, model_path)
    print("Cross-validation accuracy:", {name: round(score, 3) for name, score in scores.items()})
    print("Selected model:", best_name)
    print("Test accuracy:", round(test_accuracy, 3))
    return best_model, scores