import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

DATASET_PATH = "../dataset"
AUGMENTED_PATH = "../augmented_dataset"

aug_per_image = 2 

class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

for cname in class_names:
    folder = os.path.join(AUGMENTED_PATH, cname)
    os.makedirs(folder, exist_ok=True)

datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3]
)

for cname in class_names:
    original_folder = os.path.join(DATASET_PATH, cname)
    save_folder = os.path.join(AUGMENTED_PATH, cname)

    for img_name in os.listdir(original_folder):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(original_folder, img_name)

        try:
            img = load_img(img_path)  
        except Exception as e:
            print(f"Skipping file {img_name}: {e}")
            continue

        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)

        i = 0
        for batch in datagen.flow(x, batch_size=1, save_to_dir=save_folder,
                                  save_prefix='aug', save_format='jpg'):
            i += 1
            if i >= aug_per_image:
                break
