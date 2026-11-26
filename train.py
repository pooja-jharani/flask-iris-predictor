"""Train a Random Forest on the Iris dataset and save it.

Run once:  python train.py
Creates model.joblib, which app.py loads.
"""
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).parent / "model.joblib"


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Test accuracy: {accuracy:.3f}")

    joblib.dump(
        {
            "model": model,
            "target_names": [str(n) for n in iris.target_names],
            "accuracy": round(float(accuracy), 3),
        },
        MODEL_PATH,
    )
    print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
