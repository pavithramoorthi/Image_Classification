import os
from PIL import Image

folders = [
    "dataset_split/train",
    "dataset_split/test"
]

converted = 0
failed = 0

for folder in folders:

    print("\nChecking:", folder)

    for root, dirs, files in os.walk(folder):

        for file in files:

            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            path = os.path.join(root, file)
            temp_path = path + ".temp"

            try:
                # Open and convert image
                with Image.open(path) as img:
                    img.load()
                    rgb_image = img.convert("RGB")

                # Save to temporary file
                rgb_image.save(temp_path, format="JPEG")

                # Replace original after closing it
                os.replace(temp_path, path)

                converted += 1

            except Exception as e:

                failed += 1
                print("Failed:", path)
                print("Error:", e)

                if os.path.exists(temp_path):
                    os.remove(temp_path)

print("\n------------------------")
print("IMAGE CONVERSION COMPLETED")
print("------------------------")
print("Converted:", converted)
print("Failed:", failed)