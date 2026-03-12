import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------- Dataset Loading --------
dataset_path = "dataset"
categories = os.listdir(dataset_path)
images, labels = [], []

print("Checking dataset folders...")
for category in categories:
    folder = os.path.join(dataset_path, category)
    files = os.listdir(folder)
    print(f"Found folder: {category} with {len(files)} files")
    for idx, file in enumerate(files):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (224, 224))
        images.append(img)
        labels.append(categories.index(category))

images = np.array(images, dtype="float32") / 255.0
labels = to_categorical(np.array(labels), num_classes=len(categories))
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

print(f"Dataset loaded successfully! Total images: {len(images)}")
print(f"Categories detected: {categories}")

# -------- Data Augmentation --------
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)
datagen.fit(X_train)

# -------- Model Building / Loading --------
model_path = "garbage_model.h5"
if os.path.exists(model_path):
    model = load_model(model_path)
    print(f"Loaded existing model '{model_path}'")
else:
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(len(categories), activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    # Freeze all layers except last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    for layer in base_model.layers[-20:]:
        layer.trainable = True

    # Compile model
    model.compile(optimizer=Adam(0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    print("Model compiled successfully!")

    # -------- Training --------
    print("Training started...")
    history = model.fit(datagen.flow(X_train, y_train, batch_size=32),
                        validation_data=(X_test, y_test),
                        epochs=20)  # increased from 5 to 20
    model.save(model_path)
    print(f"Model trained and saved successfully as '{model_path}'")

# -------- Webcam Testing --------
print("Starting webcam. Press 'q' to exit.")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    img = cv2.resize(frame, (224,224)) / 255.0
    pred = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
    confidence = np.max(pred)
    label = categories[np.argmax(pred)]

    # Only show label if confidence > 50%
    if confidence > 0.5:
        text = f"{label} ({int(confidence*100)}%)"
    else:
        text = "Unknown"

    cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Garbage Sorting", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()