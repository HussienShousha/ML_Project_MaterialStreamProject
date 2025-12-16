import numpy as np
import os
from PreProcessing_DataSet.feature_extraction import make_features_and_labels






FEATURE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../features")
FEATURE_FOLDER = os.path.abspath(FEATURE_FOLDER)

def load_features_and_labels():
    features_path = os.path.join(FEATURE_FOLDER, "features.npy")
    labels_path = os.path.join(FEATURE_FOLDER, "labels.npy")

    if os.path.exists(features_path) and os.path.exists(labels_path):
        print("Features already exist. Loading from disk...")
    else:
        make_features_and_labels()

    X = np.load(features_path)
    y = np.load(labels_path)
    return X, y