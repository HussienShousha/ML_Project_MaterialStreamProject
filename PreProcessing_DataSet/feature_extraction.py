import os
import cv2
import numpy as np
import color_histogram_function
import lbp_histogram_function

DATA_PATH = "../augmented_dataset"
class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


folder_path = os.path.dirname(os.path.abspath(__file__))















def vector_of_data():
    X = []
    y = []

    for label, cname in enumerate(class_names):
        folder = os.path.join(DATA_PATH, cname)
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue

        for img_name in os.listdir(folder):

            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):

                img_path = os.path.join(folder, img_name)

                image = cv2.imread(img_path)
                if image is None:
                    continue

               
                color_attribute = color_histogram_function.color_histogram(image)

                
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                texture_attribute = lbp_histogram_function.lbp_histogram(gray)


                combined_feature = np.hstack([color_attribute, texture_attribute])

                X.append(combined_feature)
                y.append(label)

    
    X = np.array(X)
    y = np.array(y)

    
    np.save(os.path.join(folder_path, "features.npy"), X)

    np.save(os.path.join(folder_path, "labels.npy"), y)

    print("Features and labels saved in:", folder_path)
    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)

    return X, y




vector_of_data()



   



# X, y = vector_of_data()

# print("Feature matrix shape:", X.shape)
# print("Labels shape:", y.shape)

          
