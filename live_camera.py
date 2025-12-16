import cv2
import numpy as np
import joblib
from PreProcessing_DataSet.feature_extraction import extract_combined_features

scaler = joblib.load("models/knn_material_classifier_scaler.joblib")
model = joblib.load("models/knn_material_classifier.joblib")

class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash", "unknown"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (224, 224))

    features = extract_combined_features(frame_resized)
    features_scaled = scaler.transform([features])

    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_scaled)[0]
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        pred_label = class_names[pred_class] if confidence > 0.6 else "unknown"
    else:
        pred_class = model.predict(features_scaled)[0]
        pred_label = class_names[pred_class]

    cv2.putText(frame, f"{pred_label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Material Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
