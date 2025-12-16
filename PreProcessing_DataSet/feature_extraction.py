import os
import cv2
import numpy as np
from . import color_histogram_function
from . import lbp_histogram_function
from . import cnn_feature_function


DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../augmented_dataset")



class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../features")
os.makedirs(folder_path, exist_ok=True)  






def extract_combined_features(image):
    
    color_attribute = color_histogram_function.color_histogram(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    texture_attribute = lbp_histogram_function.lbp_histogram(gray)

    cnn_attribute = cnn_feature_function.cnn_features(image)

    feature = np.hstack([cnn_attribute, color_attribute, texture_attribute])
    return feature






def make_features_and_labels():
  

    X = []
    y = []

    for label, cname in enumerate(class_names):
        
        folder = os.path.join(DATA_PATH, cname)
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue
        


        for img_name in os.listdir(folder):
            print(f"Processing {img_name} in {cname}")  # debug

            

            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):

                img_path = os.path.join(folder, img_name)

                image = cv2.imread(img_path)
                if image is None:
                    continue


                
                combined_feature = extract_combined_features(image)

                X.append(combined_feature)
                y.append(label)

    
    X = np.array(X)
    y = np.array(y)

    
    np.save(os.path.join(folder_path, "features.npy"), X)

    np.save(os.path.join(folder_path, "labels.npy"), y)

    print("Features and labels saved in:", folder_path)
    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)

   










   





          
