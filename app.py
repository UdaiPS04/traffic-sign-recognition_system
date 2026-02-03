import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import pyttsx3

# ---------- Voice ----------
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ---------- Load model ----------
@st.cache_resource
def load_trained_model():
    return load_model("traffic_sign_model.h5")

model = load_trained_model()

# ---------- Static model accuracy ----------
MODEL_ACCURACY = 97.9

# ---------- Class names ----------
class_names = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons"
}

# ---------- UI ----------
st.title("🚦 Traffic Sign Recognition using CNN")

option = st.radio("Choose input method:", ("Upload Image", "Use Camera"))

# ---------- Prediction function ----------
def predict(image):
    img = np.array(image)
    img = cv2.resize(img, (32, 32))
    img = img / 255.0
    img = img.reshape(1, 32, 32, 3)

    prediction = model.predict(img)
    predicted_class = prediction.argmax()
    confidence = prediction[0][predicted_class] * 100
    sign_name = class_names[predicted_class]

    # store results globally (IMPORTANT)
    st.session_state.sign_name = sign_name
    st.session_state.confidence = confidence

# ---------- Upload ----------
if option == "Upload Image":
    uploaded = st.file_uploader("Upload traffic sign image", type=["jpg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, width=350)
        predict(image)

# ---------- Camera ----------
if option == "Use Camera":
    camera_image = st.camera_input("Take a photo")
    if camera_image:
        image = Image.open(camera_image).convert("RGB")
        st.image(image, width=350)
        predict(image)

# ---------- Display result ----------
if "sign_name" in st.session_state:
    st.subheader("Prediction Result")

    st.success(f"🚦 Predicted Traffic Sign: {st.session_state.sign_name}")

    st.write("📊 Prediction Confidence:")
    st.progress(st.session_state.confidence / 100)
    st.write(f"{st.session_state.confidence:.2f}%")

    st.info(f"Model Accuracy (Test Data): {MODEL_ACCURACY}%")

    if st.button("🔊 Speak Prediction"):
        speak_text(f"this sign indicates {st.session_state.sign_name}")