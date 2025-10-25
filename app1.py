import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing import image
#streamlit run app1.py


# --- PAGE CONFIG ---
st.set_page_config(page_title="Road Sign Classification", page_icon="🚦", layout="centered")

# --- TITLE ---
st.title("🚦 Road Sign Classification App")
st.write("Upload a traffic sign image and let the model predict its class!")

# --- LOAD MODEL ---
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model("final_cnn.h5")
    return model

model = load_model()

# --- LOAD LABELS ---
labels_path = r"C:\Users\SAMSUNG\Desktop\OL DaDs\DL Project\labels.csv"
labels_df = pd.read_csv(labels_path)

# --- MODEL INFO ---
st.sidebar.header("📊 Model Information")
st.sidebar.write("**Model:** CNN (2 Conv layers, 1 Dense layer)")
st.sidebar.write("**Accuracy:** ~90% on training, ~80% on validation")

# --- IMAGE UPLOAD ---
uploaded_file = st.file_uploader("Upload a traffic sign image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show the uploaded image
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    # Preprocess the image
    img = image.load_img(uploaded_file, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0


    # Predict
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction, axis=1)[0]

    # Map class ID to name
    if predicted_class in labels_df["ClassId"].values:
        predicted_name = labels_df.loc[labels_df["ClassId"] == predicted_class, "Name"].values[0]
        st.success(f"### 🏁 Predicted Class: {predicted_name}")
        st.write(f"**Class ID:** {predicted_class}")
    else:
        st.error(f"Class ID {predicted_class} not found in labels file.")

    # Show prediction probabilities
    st.write("### 🔍 Prediction Probabilities:")
    probs = pd.DataFrame(prediction, columns=[f"Class {i}" for i in range(prediction.shape[1])])
    st.dataframe(probs.T.style.format("{:.3f}"))
else:
    st.info("👆 Please upload an image to make a prediction.")

