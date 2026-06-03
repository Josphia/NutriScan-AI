import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image
import numpy as np
import google.generativeai as genai

GEMINI_API_KEY = "YOUR_API_KEY_HERE"

genai.configure(api_key=GEMINI_API_KEY)

@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model = load_model()

st.title("🍎 Food Nutrition Analyzer")

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    img = image.resize((224, 224))

    img_array = np.array(img)

    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)
    
    predictions = model.predict(img_array)

    decoded = decode_predictions(
        predictions,
        top=1
    )[0]

    food_name = decoded[0][1]

    confidence = decoded[0][2] * 100

    st.subheader("Detected Food")

    st.write(
        f"**{food_name}** "
        f"({confidence:.2f}% confidence)"
    )

    prompt = f"""
    The food detected is {food_name}.

    Give:

    1. Calories per 100g
    2. Protein
    3. Carbohydrates
    4. Fat
    5. Vitamins
    6. Minerals

    Format neatly.
    """

    try:
        gemini_model = genai.GenerativeModel(
            "gemini-2.5-flash"
        )

        response = gemini_model.generate_content(
            prompt
        )

        st.subheader("Nutrition Information")

        st.write(response.text)

    except Exception as e:
        st.error(f"Gemini Error: {e}")