import os
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------
# 1. Dataset Paths
# --------------------------------

train_path = "small_dataset/train"
test_path = "small_dataset/test"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16
EPOCHS = 3

# --------------------------------
# 2. Convert Images to RGB
# --------------------------------

folders = [train_path, test_path]

print("Checking selected images...")

for folder in folders:

    for root, dirs, files in os.walk(folder):

        for file in files:

            path = os.path.join(root, file)

            try:
                with Image.open(path) as img:
                    img.load()
                    rgb = img.convert("RGB")

                    # Save as temporary JPEG
                    temp_path = path + ".temp.jpg"
                    rgb.save(temp_path, format="JPEG")

                os.replace(temp_path, path)

            except Exception as e:
                print("Removing:", path)

                if os.path.exists(path):
                    os.remove(path)

print("Image conversion completed!")

# --------------------------------
# 3. Load Training Dataset
# --------------------------------

train_data = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=42,
    label_mode="binary"
)

# --------------------------------
# 4. Load Validation Dataset
# --------------------------------

validation_data = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=42,
    label_mode="binary"
)

# --------------------------------
# 5. Load Testing Dataset
# --------------------------------

test_data = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("\nDataset Loaded Successfully!")

print("Classes:", train_data.class_names)

# --------------------------------
# 6. Improve Performance
# --------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
validation_data = validation_data.prefetch(AUTOTUNE)
test_data = test_data.prefetch(AUTOTUNE)

# --------------------------------
# 7. Build CNN Model
# --------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(64, 64, 3)),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(
        16, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(1, activation="sigmoid")

])

# --------------------------------
# 8. Compile Model
# --------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN Model Created Successfully!")

model.summary()

# --------------------------------
# 9. Train Model
# --------------------------------

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)

# --------------------------------
# 10. Evaluate Model
# --------------------------------

loss, accuracy = model.evaluate(test_data)

print("\n--------------------------")
print("TEST RESULTS")
print("--------------------------")

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# --------------------------------
# 11. Save Model
# --------------------------------

os.makedirs("outputs", exist_ok=True)

model.save("outputs/cats_dogs_cnn.keras")

print("\nModel Saved Successfully!")

# --------------------------------
# 12. Accuracy Graph
# --------------------------------

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("outputs/accuracy.png")
plt.show()

# --------------------------------
# 13. Loss Graph
# --------------------------------

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.savefig("outputs/loss.png")
plt.show()

print("\nCNN PROJECT COMPLETED SUCCESSFULLY!")