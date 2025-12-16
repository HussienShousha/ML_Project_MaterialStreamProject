import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "PreProcessing_DataSet"))

import cv2
import joblib
import numpy as np
import color_histogram_function  # type: ignore  # noqa: E402
import lbp_histogram_function  # type: ignore  # noqa: E402
import cnn_feature_function  # type: ignore  # noqa: E402



# Saved model paths (produced by svm_algo.py)
SCALER_PATH = ROOT / "features" / "svm_material_classifier_scaler.joblib"
MODEL_PATH = ROOT / "features" / "svm_material_classifier.joblib"

# Class labels
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
UNKNOWN_NAME = "unknown"

# Load scaler and SVM model (simple style, no functions)
scaler = joblib.load(SCALER_PATH)
svm = joblib.load(MODEL_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    sys.exit(1)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Resize for speed; adjust or remove if desired
    frame_resized = cv2.resize(frame, (256, 256))

    # Inline feature extraction (same as training)
    color_attr = color_histogram_function.color_histogram(frame_resized)
    gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    texture_attr = lbp_histogram_function.lbp_histogram(gray)
    cnn_attr = cnn_feature_function.cnn_features(frame_resized)
    feats = np.hstack([color_attr, texture_attr, cnn_attr]).reshape(1, -1)

    feats_scaled = scaler.transform(feats)
    probs = svm.predict_proba(feats_scaled)[0]
    pred_id = int(np.argmax(probs))
    pred_prob = float(probs[pred_id])

    # Simple unknown handling: if confidence too low, mark as unknown
    threshold = 0.6
    if pred_prob < threshold:
        display_name = UNKNOWN_NAME
    else:
        display_name = CLASS_NAMES[pred_id]

    text = f"{display_name} ({pred_prob:.2f})"
    cv2.putText(frame_resized, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Live SVM Classification", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


