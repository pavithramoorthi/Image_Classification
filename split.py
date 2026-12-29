import os
import shutil
from sklearn.model_selection import train_test_split

source_path = "dataset/PetImages"
output_path = "dataset_split"

categories = ["Cat", "Dog"]

for category in categories:

    image_folder = os.path.join(source_path, category)
    images = os.listdir(image_folder)

    train_images, test_images = train_test_split(
        images, test_size=0.2, random_state=42
    )

    train_folder = os.path.join(output_path, "train", category)
    test_folder = os.path.join(output_path, "test", category)

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    for image in train_images:
        shutil.copy(
            os.path.join(image_folder, image),
            os.path.join(train_folder, image)
        )

    for image in test_images:
        shutil.copy(
            os.path.join(image_folder, image),
            os.path.join(test_folder, image)
        )

    print(category)
    print("Training Images:", len(train_images))
    print("Testing Images:", len(test_images))
    print("----------------------")

print("Dataset Splitting Completed!")