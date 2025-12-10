MaterialStreamProject – Detailed Explanation
Project Goal

We want to classify waste materials into 6 classes: cardboard, glass, metal, paper, plastic, trash.

The project uses image processing and a k-NN classifier.

The steps are:

Data Augmentation – Make your dataset bigger and more varied.

Feature Extraction – Convert images into numerical vectors that a machine learning algorithm can understand.

Model Training – Train a k-NN classifier and check its accuracy.




Project Files & Roles
1. PreProcessing_DataSet/data_augmentation.py

Purpose:

Create augmented images from your original images.

Increases dataset size and adds variety (rotation, zoom, shift, flip, brightness).

Input:

../dataset → Original images organized by class.

Output:

../augmented_dataset → Contains transformed images for each class.

Usage:

cd PreProcessing_DataSet
python data_augmentation.py


Why Run First:

Feature extraction depends on having enough images in ../augmented_dataset.






2. PreProcessing_DataSet/color_histogram_function.py

Purpose:

Extract color information from an image.

Creates a numerical vector representing how many pixels have certain red, green, and blue values.

Notes:

Do not run directly.

Imported by feature_extraction.py.




3. PreProcessing_DataSet/lbp_histogram_function.py

Purpose:

Extract texture information using Local Binary Patterns (LBP).

Captures the surface pattern of an object (rough, smooth, lines, etc.).

Notes:

Helps distinguish materials with similar colors (e.g., cardboard vs. plastic).

Do not run directly.





4. PreProcessing_DataSet/feature_extraction.py

Purpose:

Converts images in ../augmented_dataset into numerical feature vectors.

Combines color histogram + LBP texture into one vector for each image.

Output:

features.npy → Matrix of shape (num_images, num_features) (X)

Each row = one image’s combined features

Example: (211, 768) → 211 images, each with 768 features

labels.npy → Array of shape (num_images,) (y)

Each value = class label (0 to 5)

Usage:

cd PreProcessing_DataSet
python feature_extraction.py


Why Run After Augmentation:

Needs the augmented images to extract features from.

Flow inside script:

Loop through each class folder.

Read each image.

Compute color histogram.

Convert image to grayscale → compute LBP histogram.

Combine color + LBP → single vector.

Append vector to X and class label to y.

Save X and y as .npy files.




5. ML_Algorithms/knn_algo.py

Purpose:

Train a k-NN classifier using the features from features.npy and labels.npy.

Test its accuracy on a test set.

Usage:

cd ML_Algorithms
python knn_algo.py


What happens inside:

Load features.npy → X, labels.npy → y

Split data into training (80%) and testing (20%)

Train k-NN classifier (default k=3) on training data

Predict labels for test data

Compute accuracy and optionally a classification report

Output Example:

Accuracy: 73.83%


Notes:
Run after feature extraction.





Install Dependencies:
pip install -r requirements.txt
If you installed a new library, run:
pip freeze > requirements.txt


when you run any file use that:

python <any file>.py