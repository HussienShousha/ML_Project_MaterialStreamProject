import os
import cv2
import matplotlib.pyplot as plt



DATASET_PATH = "./augmented_dataset"


class_names = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]


print("Number of images in each class:")
for cname in class_names:
    folder = os.path.join(DATASET_PATH, cname)
    count  = len(os.listdir(folder))
    print(f"{cname}: {count} images")



plt.figure(figsize=(15, 8))


for i, cname in enumerate(class_names):
    folder = os.path.join(DATASET_PATH, cname)
    first_image_name = os.listdir(folder)[0]
    img_path = os.path.join(folder, first_image_name)

    img = cv2.imread(img_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 4, i+1)

    plt.imshow(img)

    plt.title(cname)

    plt.axis("off")






plt.tight_layout()
plt.show()