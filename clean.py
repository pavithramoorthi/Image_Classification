import os
from PIL import Image

dataset_path = "dataset/PetImages"

categories = ["Cat", "Dog"]

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    corrupted = 0
    valid = 0

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image_name)

        try:
            img = Image.open(image_path)
            img.verify()
            valid += 1

        except:
            corrupted += 1
            os.remove(image_path)

    print(category)
    print("Valid Images:", valid)
    print("Corrupted Images Removed:", corrupted)
    print("------------------------")

print("Dataset Cleaning Completed!")