import os
import random
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array, save_img


DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../dataset")
AUGMENTED_PATH = os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../augmented_dataset"), exist_ok=True) or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../augmented_dataset")
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

for cname in CLASS_NAMES:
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


image_counts = {}
for cname in CLASS_NAMES:
    original_folder = os.path.join(DATASET_PATH, cname)
    save_folder = os.path.join(AUGMENTED_PATH, cname)
    count = 0

    if not os.path.exists(original_folder):
        print(f"Folder not found: {original_folder}, skipping...")
        continue

    for img_name in os.listdir(original_folder):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(original_folder, img_name)
        try:
            img = load_img(img_path)
        except Exception as e:
            print(f"Skipping corrupted file {img_name}: {e}")
            continue

        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)

        save_img(os.path.join(save_folder, img_name), x[0])
        count += 1

    image_counts[cname] = count


max_count = max(image_counts.values())
print(f"Max class size: {max_count}")

for cname in CLASS_NAMES:
    save_folder = os.path.join(AUGMENTED_PATH, cname)
    current_count = image_counts.get(cname, 0)
    needed = max_count - current_count

    if needed <= 0:
        continue

    print(f"Augmenting {cname}: {needed} images needed")

    images = [
        os.path.join(save_folder, f)
        for f in os.listdir(save_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for i in range(needed):
        img_path = random.choice(images)
        img = load_img(img_path)
        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)

        batch = next(datagen.flow(
            x,
            batch_size=1,
            save_to_dir=save_folder,
            save_prefix='aug',
            save_format='jpg'
        ))

