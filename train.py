import cv2
import pandas as pd
import numpy as np
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
data = pd.read_csv("train.csv")

images = []
labels = []
for i in range(len(data)):
    img_path = data.loc[i,"Path"]
    label = data.loc[i,"ClassId"]
    img = cv2.imread(img_path)
    if img is None:
        continue
    img = cv2.resize(img, (32,32))
    img = img / 255.0

    images.append(img)
    labels.append(label)

X = np.array(images)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(43, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#Train
model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    batch_size=64
)

model.save("traffic_sign_model.h5")

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
accuracy = accuracy_score(y_test, y_pred_classes)
print("Test Accuracy:", accuracy * 100, "%")

img = cv2.imread("Test/00001.png")
img = cv2.resize(img, (32,32))
img = img / 255.0
img = img.reshape(1,32,32,3)

pred = model.predict(img)
predicted_class = pred.argmax()
confidence = pred[0][predicted_class] * 100

class_names = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    14: "Stop",
    17: "No entry"
}

print("Traffic Sign:", class_names.get(predicted_class, "Unknown"))
print("Confidence:", round(confidence,2), "%")