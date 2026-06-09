import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_and_save():
    # ── 1. Load & inspect data ──────────────────────────────────────────────
    data = pd.read_csv("medical_dataset_final_v2_5000.csv")
    data.columns = data.columns.str.strip()

    print("=== Dataset Overview ===")
    print(f"Shape       : {data.shape}")
    print(f"Diseases    : {data['disease'].nunique()}")
    print(f"Missing vals: {data.isnull().sum().sum()}")
    print("\nDisease distribution:")
    print(data['disease'].value_counts().to_string())
    print()

    # ── 2. Encode categorical columns ──────────────────────────────────────
    data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})

    le = LabelEncoder()
    data['disease'] = le.fit_transform(data['disease'])

    # ── 3. Features & target ───────────────────────────────────────────────
    X = data.drop("disease", axis=1)
    y = data["disease"]

    # ── 4. Train / Test split (fixed random_state + stratify) ─────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y          # ensures equal disease ratios in both splits
    )

    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}\n")

    # ── 5. Build & train model ─────────────────────────────────────────────
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=2,
            class_weight="balanced",
            random_state=42
        ))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    # ── 6. Evaluate ────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {round(acc * 100, 2)}%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # ── 7. Save ────────────────────────────────────────────────────────────
    model_data = {
        "model"   : model,
        "le"      : le,
        "symptoms": X.columns.tolist()
    }
    joblib.dump(model_data, "medi_predict_model.joblib")
    print("\nModel saved successfully as 'medi_predict_model.joblib'")

if __name__ == "__main__":
    train_and_save()
