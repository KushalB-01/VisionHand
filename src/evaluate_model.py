import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# File paths
DATA_FILE = "data/gestures_test.csv"
MODEL_FILE = "models/gesture_model.pkl"

# Load test dataset
data = pd.read_csv(DATA_FILE)

X_test = data.drop("label", axis=1)
y_test = data["label"]

# Load existing trained model
model = joblib.load(MODEL_FILE)

# Predict gestures
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n========== VISIONHAND MODEL EVALUATION ==========")

print(f"\nTotal test samples: {len(data)}")
print(f"Number of features: {X_test.shape[1]}")
print(f"Model accuracy: {accuracy * 100:.2f}%")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# Confusion matrix
labels = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# Display and save confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    cmap="Blues",
    values_format="d",
    xticks_rotation=30
)

plt.title("VisionHand - Gesture Recognition Confusion Matrix")
plt.tight_layout()

plt.savefig("data/confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion matrix saved to data/confusion_matrix.png")