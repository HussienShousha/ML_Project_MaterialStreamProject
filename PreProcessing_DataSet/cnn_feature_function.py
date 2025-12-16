import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


IMG_SIZE = (224, 224)

cnn_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)



def cnn_features(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMG_SIZE)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)  # normalizes properly
    features = cnn_model.predict(image, verbose=0)
    return features.flatten()

