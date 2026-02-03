import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("traffic_sign_model.h5")

img = cv2.imread("Test/00001.png")
img = cv2.resize(img, (32,32))
img = img / 255.0
img = img.reshape(1,32,32,3)

pred = model.predict(img)
print("Predicted class:", pred.argmax())