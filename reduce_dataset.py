import os
import random
import shutil

random.seed(42)

source = "dataset_split"
destination = "small_dataset"

# Old small_dataset folder delete
if os.path.exists(destination):
    shutil.rmtree(destination)

for split in ["train", "test"]:

    for category in ["Cat", "Dog"]:

        source_folder = os.path.join(source, split, category)
        destination_folder = os.path.join(destination, split, category)

        os.makedirs(destination_folder, exist_ok=True)

        images = [
            f for f in os.listdir(source_folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        count = 80 if split == "train" else 20

        selected = random.sample(images, count)

        for image in selected:

            shutil.copy2(
                os.path.join(source_folder, image),
                os.path.join(destination_folder, image)
            )

        print(split, category, len(selected))

print("\n200 Images Dataset Created Successfully!")