# Traffic Sign Recognition using CNN

This project implements a **Traffic Sign Recognition System** using a **Convolutional Neural Network (CNN)**.  
The trained deep learning model classifies traffic sign images and is deployed using **Streamlit** with features such as image upload, camera input, confidence display, accuracy display, and voice output.

---

## Project Overview

Traffic sign recognition is an important application of computer vision in **autonomous driving and intelligent transportation systems**.  
In this project, a CNN model is trained on labeled traffic sign images to automatically recognize and classify traffic signs into predefined categories.

---

## Technologies Used

### 🔹 Programming Language
- **Python 3.10**

### 🔹 Deep Learning & Machine Learning
- **TensorFlow (Keras)** – CNN model building and training
- **NumPy** – Numerical operations
- **Scikit-learn** – Model evaluation (accuracy)

### 🔹 Image Processing
- **OpenCV (cv2)** – Image resizing and preprocessing
- **Pillow (PIL)** – Image handling in Streamlit

### 🔹 Web Deployment
- **Streamlit** – Web-based user interface

### 🔹 Additional Features
- **pyttsx3** – Text-to-speech (voice output)

---

## Model Architecture (CNN)

The CNN model consists of:
- Convolution layers for feature extraction
- MaxPooling layers for dimensionality reduction
- Fully connected dense layers for classification
- Softmax output layer for multi-class prediction

**Input image size:** 32 × 32 × 3  
**Number of classes:** 43 traffic sign categories

---

## Working of the Project

1. **Dataset Loading**
   - Traffic sign images are read using file paths from a CSV file.
   - Images are resized and normalized.

2. **Model Training**
   - CNN is trained on the training dataset.
   - Model performance is evaluated on test data.
   - Trained model is saved as `traffic_sign_model.h5`.

3. **Prediction Process**
   - User uploads an image or captures one using the camera.
   - Image is preprocessed and passed to the CNN.
   - Model predicts the traffic sign class.
   - Confidence score is calculated using softmax probability.

4. **Output Display**
   - Predicted traffic sign name
   - Prediction confidence (percentage)
   - Overall model accuracy
   - Voice output announcing the prediction

---

### Deployment

The trained model is deployed using **Streamlit**, providing:
- Image upload option
- Camera input option
- Confidence visualization
- Voice-based prediction output

###  Run the Application

```bash
streamlit run app.py