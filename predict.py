import tensorflow as tf
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog
import os

# Load trained model
model = tf.keras.models.load_model(
    "outputs/cats_dogs_cnn.keras"
)

# Image size
IMAGE_SIZE = (64, 64)

# Select image
root = tk.Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Cat or Dog Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png")
    ]
)

if image_path:

    # Load image
    img = Image.open(image_path).convert("RGB")

    # Resize image
    img = img.resize(IMAGE_SIZE)

    # Convert to array
    img_array = np.array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    probability = prediction[0][0]

    if probability >= 0.5:
        result = "DOG"
        confidence = probability * 100
    else:
        result = "CAT"
        confidence = (1 - probability) * 100

    print("\n-------------------------")
    print("IMAGE CLASSIFICATION")
    print("-------------------------")

    print("Selected Image:", os.path.basename(image_path))
    print("Prediction:", result)
    print("Confidence:", round(float(confidence), 2), "%")

    print("-------------------------")

else:
    print("No image selected!")
    