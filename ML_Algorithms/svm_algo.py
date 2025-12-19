import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .find_features import load_features_and_labels

X, y = load_features_and_labels()
class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

print(f"Feature matrix shape: {X.shape}")
print(f"Labels shape: {y.shape}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

svm = SVC(
    kernel="rbf",
    C=10.0,
    gamma="scale",
    probability=True,        # Required for predict_proba
    class_weight="balanced",
    random_state=42
)

svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


print(f"\nAccuracy: {accuracy*100:.2f}%\n")

MODELS_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models"))
os.makedirs(MODELS_FOLDER, exist_ok=True)

scaler_path = os.path.join(MODELS_FOLDER, "svm_material_classifier_scaler.joblib")
model_path = os.path.join(MODELS_FOLDER, "svm_material_classifier.joblib")

joblib.dump(scaler, scaler_path, compress=3)
joblib.dump(svm, model_path, compress=3)
