import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = "data/customer_churn.csv"
MODEL_DIRECTORY = "model"
MODEL_PATH = os.path.join(MODEL_DIRECTORY, "churn_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIRECTORY, "scaler.pkl")


def train_model() -> None:
    try:
        data = pd.read_csv(DATA_PATH)

        print("Dataset loaded successfully.")
        print(data.head())

        features = data[
            [
                "tenure",
                "monthly_charges",
                "total_charges",
                "contract_type",
                "support_calls",
            ]
        ]

        target = data["churn"]

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.25,
            random_state=42,
            stratify=target,
        )

        scaler = StandardScaler()

        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)

        model = LogisticRegression()
        model.fit(x_train_scaled, y_train)

        predictions = model.predict(x_test_scaled)

        accuracy = accuracy_score(y_test, predictions)

        print(f"\nModel accuracy: {accuracy:.2f}")
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

        os.makedirs(MODEL_DIRECTORY, exist_ok=True)

        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)

        print(f"\nModel saved to: {MODEL_PATH}")
        print(f"Scaler saved to: {SCALER_PATH}")

    except FileNotFoundError:
        print(f"Dataset not found at: {DATA_PATH}")
    except Exception as error:
        print(f"Model training failed: {error}")


if __name__ == "__main__":
    train_model()