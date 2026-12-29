
from PIL import Image
import os

folders = [
    "dataset_split/train",
    "dataset_split/test"
]

for folder in folders:

    print("\nChecking:", folder)

    bad_images = 0

    for root, dirs, files in os.walk(folder):

        for file in files:

            path = os.path.join(root, file)

            try:
                with Image.open(path) as img:

                    if img.mode != "RGB":
                        print("Not RGB:", path, "| Mode:", img.mode)
                        bad_images += 1

                    img.verify()

            except Exception as e:

                print("Problem Image:", path)
                print("Error:", e)

                bad_images += 1

    print("Total Problem Images:", bad_images)

print("\nImage Checking Completed!")
