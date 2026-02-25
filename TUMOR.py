import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import sys
import cv2
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
#LOADING DATASET
DATA_DIR = Path("brain_tumor_dataset")
if not DATA_DIR.exists():
    print(f"ERROR: dataset was not found at: {DATA_DIR.resolve()}")
    sys.exit(1)
if not (DATA_DIR / "yes" ).exists() or not (DATA_DIR / "no" ).exists():
    print("ERROR: expected subfolders were not found")
    sys.exit(1)
print("DATASET IS ACTUALLY HERE:", DATA_DIR.resolve())
image_paths = []
labels = []
for label_name, label_values in [("yes", 1), ("no", 0)]:
    for img_path in (DATA_DIR / label_name).glob("*"):
        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_paths.append(str(img_path))
            labels.append(label_values)

df = pd.DataFrame({
    "path": image_paths,
    "label": labels
})
print("total number of images:", len(df))
print(df["label"].value_counts())
print(df.head())
#for seeing a SAMPLE
p = df["path"].iloc[17]
img = Image.open(p)
print("original size:", img.size)
print("mode:", img.mode)
plt.imshow(img)
plt.axis("off")
plt.show()
#CROPPING THE DARKER CORNERS
def crop_black_border(img_rgb, thr=10):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > thr
    if mask.sum() == 0:
        return img_rgb
    coords = np.where(mask)
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    cropped = img_rgb[y_min:y_max+1, x_min:x_max+1]
    return cropped

#RESIZING
TARGET_SIZE = (224, 224)
def prepare_image(img_path, target_size=TARGET_SIZE):
    img =Image.open(img_path).convert("RGB")
    img_np =np.array(img)
    img_np = crop_black_border(img_np)
    img_pil = Image.fromarray(img_np)
    img_resized = img_pil.resize(target_size)
    return img_resized
#BEFORE & AFTER
img_np = np.array(Image.open(p).convert("RGB"))
processed = prepare_image(p)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img_np)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("crop+resized")
plt.imshow(processed)
plt.axis("off")

plt.show()
#X, y
X = []
y = []
for _, row in df.iterrows():
    img_path = row["path"]
    label = row["label"]
    img_pil = prepare_image(img_path)
    img_arr = np.array(img_pil)
    y.append(label)
    X.append(img_arr)
X = np.array(X)
y = np.array(y)
print("X shape:", X.shape)
print("y shape:", y.shape)
print("X dtype:", X.dtype)
print("y unique:", np.unique(y, return_counts=True))
#NORMALIZATION
X = X.astype("float32") / 255.0
print("after normalization -> min, max:", X.min(), X.max())
#SPLIT
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("TRAIN:", X_train.shape, y_train.shape)
print("TEST:", X_val .shape, y_val.shape)
print("TRAIN LABEL COUNTS:", np.unique(y_train, return_counts=True))
print("VAL LABEL COUNTS:", np.unique(y_val, return_counts=True))
#testing that train set is correctly loaded
for i in range(6):
    plt.subplot(2, 3, i+1)
    plt.imshow(X_train[i])
    plt.title(f"label={y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()
#trying to improve loss value by using Data Augmentation
data_augmentation = keras.Sequential([
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64,activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

#compiling the model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
#the model tries to learn from X_train & y_train and check each epock on X_val
#for controlling overfitting i will use EarlyStopping
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)
#train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    callbacks=[early_stop]
)
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.xlabel("epoch")
plt.ylabel("loss_value")
plt.legend()
plt.title("Loss Curve")
plt.show()
y_prob = model.predict(X_val).ravel()
y_pred = (y_prob >=0.5).astype(int)
print(confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred, digits=4))