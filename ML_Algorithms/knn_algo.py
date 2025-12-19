from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import os
import joblib

from .find_features import load_features_and_labels






X,y = load_features_and_labels()


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
k = 3

knn = KNeighborsClassifier(n_neighbors=k)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


print(f"\nAccuracy: {accuracy*100:.2f}%")


MODELS_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models"))
os.makedirs(MODELS_FOLDER, exist_ok=True)

joblib.dump(knn, os.path.join(MODELS_FOLDER, "knn_material_classifier.joblib"), compress=3)
joblib.dump(scaler, os.path.join(MODELS_FOLDER, "knn_material_classifier_scaler.joblib"), compress=3)
