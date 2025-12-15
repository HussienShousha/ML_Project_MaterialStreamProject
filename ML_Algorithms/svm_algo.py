import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load features and labels
X = np.load("../features/features.npy")
y = np.load("../features/labels.npy")

# Standardize features (normalize)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Define SVM model
svm = SVC(
    kernel="rbf",
    C=10.0,
    gamma="scale",
    probability=True,  # needed later for 'unknown' handling
    random_state=42,
)

# Train
svm.fit(X_train, y_train)

# Evaluate
y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nSVM Accuracy: {accuracy * 100:.2f}%\n")
print("Classification report:")
print(classification_report(y_test, y_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save scaler and model for later use (deployment / competition)
scaler_path = "../features/svm_material_classifier_scaler.joblib"
model_path = "../features/svm_material_classifier.joblib"

joblib.dump(scaler, scaler_path)
joblib.dump(svm, model_path)

print(f"\nSaved scaler to: {scaler_path}")
print(f"Saved SVM model to: {model_path}")
