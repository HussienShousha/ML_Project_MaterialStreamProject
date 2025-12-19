# MaterialStreamProject

## 📌 Overview
MaterialStreamProject is an image-based waste material classification system designed to classify waste into **six primary categories**:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The project combines **traditional computer vision features** with **deep learning–based features** and uses **machine learning classifiers** (primarily SVM) to achieve robust classification performance.

---

## 🧠 System Architecture

The system follows a modular pipeline:

1. **Dataset Preparation**
   - Original dataset is stored in `dataset/`
   - Data augmentation is applied to balance classes
   - Augmented dataset is stored in `augmented_dataset/`

2. **Feature Extraction**
   - **CNN Features**: Extracted using a pre-trained MobileNetV2 (ImageNet weights)
   - **Color Features**: RGB color histogram
   - **Texture Features**: Local Binary Pattern (LBP) histogram
   - All features are concatenated into a single feature vector

3. **Classification**
   - Support Vector Machine (SVM) is used as the primary classifier
   - KNN is implemented for comparison
   - Features are standardized using `StandardScaler`

4. **Inference**
   - Offline evaluation on validation data
   - Real-time inference using a live camera

---

## 📁 Project Structure

```
MaterialStreamProject/
│
├── dataset/                  # Original dataset
├── augmented_dataset/        # Balanced dataset after augmentation
├── features/                 # Saved feature matrices (features.npy, labels.npy)
│
├── PreProcessing_DataSet/
│   ├── cnn_feature_function.py
│   ├── color_histogram_function.py
│   ├── lbp_histogram_function.py
│   ├── feature_extraction.py
│   └── data_augmentation.py
│
├── ML_Algorithms/
│   ├── knn_algo.py
│   ├── svm_algo.py
│   └── find_features.py
│
├── models/                   # Trained models and scalers
│   ├── svm_material_classifier.joblib
│   ├── svm_material_classifier_scaler.joblib
│   ├── knn_material_classifier.joblib
│   └── knn_material_classifier_scaler.joblib
│
├── live_camera.py             # Real-time classification
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Install Dependencies

Make sure Python 3.9+ is installed.

```bash
pip install -r requirements.txt
```

If you install a new library during development, update the dependencies using:

```bash
pip freeze > requirements.txt
```

---

## ▶️ How to Run the Project

Follow the commands **in the exact order** below:

### 1️⃣ Install required libraries

```bash
pip install -r requirements.txt
```

### 2️⃣ Train the SVM classifier

This command:
- Loads extracted features
- Scales the features
- Trains the SVM classifier
- Saves the trained model and scaler in `models/`

```bash
python -m ML_Algorithms.svm_algo
```

### 3️⃣ Run real-time classification (Live Camera)

This script:
- Loads the trained SVM model and scaler
- Captures frames from the webcam
- Extracts features per frame
- Predicts the material class in real time

```bash
python .\live_camera.py
```

---

## 💾 Model Files (Competition Submission)

The following files are generated after training and are required for submission:

- `svm_material_classifier.joblib`
- `svm_material_classifier_scaler.joblib`

These files contain the trained model and preprocessing pipeline.

**Exact submission statement:**

> “The final submission includes the trained SVM classifier and its corresponding feature scaler, serialized using joblib, enabling reproducible inference without retraining.”

---

## 📊 Feature Extraction Details

### 🔹 CNN Features
- Model: MobileNetV2
- Pre-trained on ImageNet
- Output: 2048-dimensional feature vector

### 🔹 Color Histogram
- RGB color space
- 8×8×8 bins
- Captures color distribution

### 🔹 LBP Texture Features
- Radius: 3
- Points: 24
- Uniform LBP histogram
- Captures surface texture

---

## 🧪 Classification Models

| Model | Description | Notes |
|------|-------------|------|
| SVM | Support Vector Machine | Best accuracy and robustness |
| KNN | K-Nearest Neighbors | Used for comparison only |

SVM was selected for final submission due to superior generalization performance and stability across all six classes.

---

## 📷 Live Camera Notes

- Ensure proper lighting for best accuracy
- Webcam must be accessible by OpenCV
- Press `Q` to exit live camera mode

---

## 🧩 Requirements

All required libraries are listed in `requirements.txt`, including:
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- Joblib

---

## ✅ Final Notes

- No retraining is required for inference
- Models are fully reproducible
- Codebase is modular and extensible
- Ready for academic evaluation and competition submission

---

📌 **Author**: MaterialStream Project Team

