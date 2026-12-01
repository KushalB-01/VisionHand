import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =====================================
# CONFIGURATION
# =====================================

DATA_FILE = "data/gestures.csv"
MODEL_FILE = "models/gesture_model.pkl"

LABEL_COLUMN = "label"


# =====================================
# LOAD DATASET
# =====================================

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]

print("Dataset shape:", df.shape)
print("Number of features:", X.shape[1])
print("Gesture classes:", list(y.unique()))


# =====================================
# SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# TRAIN RANDOM FOREST
# =====================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# =====================================
# EVALUATION
# =====================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )
)

print("\nClass Labels:", model.classes_)


# =====================================
# FEATURE IMPORTANCE
# =====================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance.to_string(index=False))


# =====================================
# SAVE MODEL
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Location:", MODEL_FILE)