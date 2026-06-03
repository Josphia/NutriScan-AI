import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)

@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model = load_model()

st.title("NutriScan AI 🍎")

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    img = image.resize((224, 224))

    img_array = np.array(img, dtype=np.float32)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    st.write("Image Shape:", img_array.shape)

    try:
        predictions = model.predict(img_array)

        decoded = decode_predictions(
            predictions,
            top=1
        )[0]

        food_name = decoded[0][1]
        confidence = decoded[0][2] * 100

        st.subheader("Detected Food")

        st.success(
            f"{food_name} ({confidence:.2f}% confidence)"
        )

        prompt = f"""
        The detected food is {food_name}.

        Create a fitness-focused nutrition report.

        Include:

        🏷 Food Name

        🔥 Calories per 100g

        💪 Protein
        🍚 Carbohydrates
        🥑 Healthy Fats
        🌾 Fiber

        🏋️ Fitness Rating (out of 10)

        ❤️ Best For:
        - Weight Loss
        - Muscle Gain
        - General Health

        🌟 Key Benefits

        Use markdown tables where appropriate.
        Keep the output simple, modern and attractive.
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

    except Exception as e:
        st.error(f"Prediction Error: {e}")