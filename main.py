import base64
from pathlib import Path

import streamlit as st
import tensorflow as tf

from about import show_about
from disease_recognition import show_prediction_page


MODEL_PATH = "models/trained_model.keras"
CLASS_NAMES_PATH = "class_names.txt"
DEFAULT_IMAGE_SIZE = (128, 128)
CONFIDENCE_LIMIT = 70.0
APP_DIR = Path(__file__).resolve().parent
STYLE_PATH = APP_DIR / "style.css"
BACKGROUND_IMAGES = {
    "Home": "Images/background/Home.png",
    "About": "Images/background/About.png",
    "Disease Recognition": "Images/background/Prediction.png",
}


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="leaf",
    layout="wide"
)


def load_global_css():
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_global_css()


FALLBACK_CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    path = Path(CLASS_NAMES_PATH)
    if path.exists():
        names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if names:
            return names
    return FALLBACK_CLASS_NAMES


@st.cache_data
def image_to_data_uri(image_path):
    path = APP_DIR / image_path
    if not path.exists():
        return ""

    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(path.suffix.lower(), "image/jpeg")
    return f"data:{mime_type};base64,{encoded}"


def apply_page_background(page):
    image_uri = image_to_data_uri(BACKGROUND_IMAGES.get(page, BACKGROUND_IMAGES["Home"]))
    if not image_uri:
        return

    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                linear-gradient(90deg, rgba(2, 6, 23, 0.78), rgba(5, 46, 22, 0.38)),
                url("{image_uri}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


def show_home():
    st.markdown(
        """
        <div class="page-shell">
            <div class="hero-panel">
                <div class="main-title">Plant Disease Detection System</div>
                <div class="sub-text">
                    A deep learning-based plant leaf disease detection and advisory system
                    with confidence scoring, image checks, visual explanation, and treatment guidance.
                </div>
            </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<div class='metric-box'><b>Dataset</b><span class='metric-value'>87K+</span><br>leaf images</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='metric-box'><b>Classes</b><span class='metric-value'>38</span><br>plant categories</div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='metric-box'><b>Validation Accuracy</b><span class='metric-value'>92.76%</span><br>model score</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="section-card">
            <h3>Project Overview</h3>
            <p>
                This system detects plant diseases from leaf images using a trained convolutional neural network.
                It provides disease prediction, confidence score, top predictions, image quality checks,
                Grad-CAM explainability, and disease-specific advisory information.
            </p>
        </div>
        <div class="section-card">
            <h3>Research Contribution</h3>
            <p>
                The project is designed as an explainable plant disease diagnosis system. It combines CNN-based
                classification with confidence-aware prediction, visual explanation using Grad-CAM, and treatment
                guidance for practical agricultural support.
            </p>
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def main():
    try:
        model = load_model()
        class_names = load_class_names()
    except Exception as error:
        st.error("Could not load model or class names.")
        st.exception(error)
        return

    st.sidebar.title("Dashboard")
    page = st.sidebar.radio(
        "Select Page",
        ["Home", "About", "Disease Recognition"]
    )
    apply_page_background(page)

    st.sidebar.markdown("---")
    st.sidebar.write("Model file:", MODEL_PATH)
    st.sidebar.write("Classes:", len(class_names))

    if page == "Home":
        show_home()
    elif page == "About":
        show_about()
    elif page == "Disease Recognition":
        show_prediction_page(model, class_names)


if __name__ == "__main__":
    main()

