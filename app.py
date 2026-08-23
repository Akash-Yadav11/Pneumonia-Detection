
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🩺",
    layout="centered"
)


# --------------------------------------------------
# Load Trained Model
# --------------------------------------------------

MODEL_PATH = "best_pneumonia_model.keras"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# --------------------------------------------------
# Image Preprocessing
# --------------------------------------------------

def preprocess_image(image):

    # Convert image to grayscale
    image = image.convert("L")

    # Resize to the model input size
    image = image.resize((64, 64))

    # Convert image to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Add grayscale channel
    image_array = np.expand_dims(
        image_array,
        axis=-1
    )

    # Convert 1-channel image to 3 channels
    image_array = np.repeat(
        image_array,
        3,
        axis=-1
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# Streamlit User Interface
# --------------------------------------------------

st.title("Pneumonia Detection")

st.write(
    "Upload a chest X-ray image to predict whether "
    "the image is Normal or indicates Pneumonia."
)

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Uploaded Chest X-Ray")

    st.image(
        image,
        caption="Uploaded Chest X-Ray",
        use_container_width=True
    )

    if st.button("Predict"):

        processed_image = preprocess_image(image)

        prediction = model.predict(
            processed_image,
            verbose=0
        )

        pneumonia_probability = float(
            prediction[0][0]
        )

        if pneumonia_probability >= 0.5:

            predicted_class = "Pneumonia"
            confidence = pneumonia_probability

        else:

            predicted_class = "Normal"
            confidence = 1 - pneumonia_probability

        st.subheader("Prediction")

        st.success(
            f"Predicted Class: {predicted_class}"
        )

        st.info(
            f"Probability: {confidence * 100:.2f}%"
        )
