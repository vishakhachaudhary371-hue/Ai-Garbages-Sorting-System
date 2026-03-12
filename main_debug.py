import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

DATASET_PATH = "dataset"
MODEL_FILE = "garbage_model.h5"
IMAGE_SIZE = (224, 224)

# -------- Dataset Debug --------
print("Checking dataset folders...")
categories = []
for folder in os.listdir(DATASET_PATH):
    path = os.path.join(DATASET_PATH, folder)
    if os.path.isdir(path):
        categories.append(folder)
        print(f"Found folder: {folder} with {len(os.listdir(path))} files")

print(f"Categories detected: {categories}")

# -------- Load Model --------
if os.path.exists(MODEL_FILE):
    print(f"Loading existing model '{MODEL_FILE}'...")
    model = load_model(MODEL_FILE)
    print("Model loaded successfully!")
else:
    print(f"ERROR: Model '{MODEL_FILE}' not found. You need to train first.")
    exit()

# -------- Webcam Test --------
print("Testing webcam...")
cap = cv2.VideoCapture(0)  # Try 1 if 0 doesn't work

if not cap.isOpened():
    print("ERROR: Cannot open webcam. Check your camera index.")
    exit()
else:
    print("Webcam opened successfully!")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    img = cv2.resize(frame, IMAGE_SIZE) / 255.0
    pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
    label = categories[np.argmax(pred)]

    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Garbage Sorting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()