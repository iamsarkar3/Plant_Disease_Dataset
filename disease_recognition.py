import matplotlib.cm as cm
import numpy as np
import pandas as pd

import streamlit as st
import tensorflow as tf
from PIL import Image, ImageStat


DEFAULT_IMAGE_SIZE = (128, 128)
CONFIDENCE_LIMIT = 70.0

REMEDIES = {
    "Apple___Apple_scab": {
        "symptoms": "Dark olive or black scabby spots on leaves and fruit.",
        "cause": "Fungal infection caused by Venturia inaequalis.",
        "treatment": "Remove infected leaves and use recommended fungicide.",
        "prevention": "Improve air circulation and avoid overhead watering."
    },
    "Apple___Black_rot": {
        "symptoms": "Brown leaf spots, fruit rot, and cankers on branches.",
        "cause": "Fungal infection caused by Botryosphaeria obtusa.",
        "treatment": "Prune infected branches and apply copper-based spray.",
        "prevention": "Remove dead wood and fallen infected fruit."
    },
    "Apple___Cedar_apple_rust": {
        "symptoms": "Orange-yellow spots on leaves.",
        "cause": "Fungal disease requiring apple and cedar hosts.",
        "treatment": "Apply fungicide early in the season.",
        "prevention": "Avoid planting apples near cedar trees."
    },
    "Apple___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Continue regular monitoring and balanced nutrition."
    },
    "Blueberry___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Maintain proper soil acidity and irrigation."
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "symptoms": "White powdery fungal growth on leaves.",
        "cause": "Powdery mildew fungal infection.",
        "treatment": "Remove affected leaves and apply sulfur-based fungicide.",
        "prevention": "Keep plants well-spaced and reduce humidity."
    },
    "Cherry_(including_sour)___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Monitor regularly for fungal symptoms."
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "symptoms": "Long gray or tan rectangular lesions on leaves.",
        "cause": "Fungal infection caused by Cercospora species.",
        "treatment": "Use suitable fungicide if infection is severe.",
        "prevention": "Use resistant varieties and crop rotation."
    },
    "Corn_(maize)___Common_rust_": {
        "symptoms": "Small reddish-brown pustules on leaves.",
        "cause": "Fungal infection caused by Puccinia sorghi.",
        "treatment": "Apply fungicide when disease appears early.",
        "prevention": "Plant resistant hybrids."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "symptoms": "Long cigar-shaped gray-green lesions.",
        "cause": "Fungal infection caused by Exserohilum turcicum.",
        "treatment": "Apply fungicide during early disease development.",
        "prevention": "Use resistant varieties and rotate crops."
    },
    "Corn_(maize)___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Maintain good field sanitation."
    },
    "Grape___Black_rot": {
        "symptoms": "Brown circular leaf spots and black shriveled fruit.",
        "cause": "Fungal infection caused by Guignardia bidwellii.",
        "treatment": "Remove infected parts and apply fungicide.",
        "prevention": "Prune vines and improve sunlight exposure."
    },
    "Grape___Esca_(Black_Measles)": {
        "symptoms": "Interveinal leaf discoloration and dark streaks.",
        "cause": "Complex fungal trunk disease.",
        "treatment": "Remove infected wood where possible.",
        "prevention": "Avoid pruning wounds during wet conditions."
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "symptoms": "Brown angular spots on grape leaves.",
        "cause": "Fungal infection.",
        "treatment": "Apply recommended fungicide.",
        "prevention": "Remove infected leaves and improve air circulation."
    },
    "Grape___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Maintain pruning and field hygiene."
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "symptoms": "Yellow shoots, blotchy mottled leaves, and poor fruit quality.",
        "cause": "Bacterial disease spread by citrus psyllids.",
        "treatment": "Remove severely infected trees and manage psyllids.",
        "prevention": "Use disease-free planting material and pest control."
    },
    "Peach___Bacterial_spot": {
        "symptoms": "Small dark spots on leaves and fruit.",
        "cause": "Bacterial infection caused by Xanthomonas.",
        "treatment": "Use copper-based bactericide if recommended.",
        "prevention": "Plant resistant varieties and avoid overhead irrigation."
    },
    "Peach___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Maintain balanced watering and pruning."
    },
    "Pepper,_bell___Bacterial_spot": {
        "symptoms": "Water-soaked spots that turn brown on leaves.",
        "cause": "Bacterial infection caused by Xanthomonas.",
        "treatment": "Remove infected plants and apply copper spray.",
        "prevention": "Use clean seeds and avoid wet foliage."
    },
    "Pepper,_bell___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Keep plants monitored and avoid excess moisture."
    },
    "Potato___Early_blight": {
        "symptoms": "Brown spots with concentric rings on older leaves.",
        "cause": "Fungal infection caused by Alternaria solani.",
        "treatment": "Remove affected leaves and apply fungicide.",
        "prevention": "Use crop rotation and avoid overhead watering."
    },
    "Potato___Late_blight": {
        "symptoms": "Dark water-soaked leaf spots and white fungal growth.",
        "cause": "Oomycete infection caused by Phytophthora infestans.",
        "treatment": "Destroy infected plants and apply protective fungicide.",
        "prevention": "Avoid high moisture and use certified seed potatoes."
    },
    "Potato___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Maintain crop rotation and field hygiene."
    },
    "Raspberry___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Prune canes and maintain airflow."
    },
    "Soybean___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Monitor for pests and nutrient deficiency."
    },
    "Squash___Powdery_mildew": {
        "symptoms": "White powdery patches on leaf surfaces.",
        "cause": "Powdery mildew fungal infection.",
        "treatment": "Apply sulfur or potassium bicarbonate spray.",
        "prevention": "Improve airflow and avoid overcrowding."
    },
    "Strawberry___Leaf_scorch": {
        "symptoms": "Purple or brown spots and scorched leaf margins.",
        "cause": "Fungal infection caused by Diplocarpon earlianum.",
        "treatment": "Remove infected leaves and apply fungicide.",
        "prevention": "Avoid wet foliage and remove plant debris."
    },
    "Strawberry___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Keep beds clean and well-drained."
    },
    "Tomato___Bacterial_spot": {
        "symptoms": "Small dark greasy spots on leaves and fruit.",
        "cause": "Bacterial infection caused by Xanthomonas.",
        "treatment": "Remove infected leaves and apply copper spray.",
        "prevention": "Use disease-free seeds and avoid overhead watering."
    },
    "Tomato___Early_blight": {
        "symptoms": "Brown spots with target-like rings on lower leaves.",
        "cause": "Fungal infection caused by Alternaria solani.",
        "treatment": "Remove infected leaves and apply fungicide.",
        "prevention": "Mulch soil and rotate crops."
    },
    "Tomato___Late_blight": {
        "symptoms": "Large dark water-soaked spots on leaves and stems.",
        "cause": "Oomycete infection caused by Phytophthora infestans.",
        "treatment": "Remove infected plants and apply fungicide quickly.",
        "prevention": "Avoid wet foliage and improve air circulation."
    },
    "Tomato___Leaf_Mold": {
        "symptoms": "Yellow spots above leaves and olive mold underneath.",
        "cause": "Fungal infection caused by Passalora fulva.",
        "treatment": "Improve ventilation and apply fungicide.",
        "prevention": "Reduce humidity in growing area."
    },
    "Tomato___Septoria_leaf_spot": {
        "symptoms": "Small circular spots with gray centers.",
        "cause": "Fungal infection caused by Septoria lycopersici.",
        "treatment": "Remove lower infected leaves and apply fungicide.",
        "prevention": "Avoid overhead watering and rotate crops."
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "symptoms": "Tiny yellow speckles and webbing on leaves.",
        "cause": "Spider mite infestation.",
        "treatment": "Spray with water, neem oil, or miticide.",
        "prevention": "Maintain humidity and inspect leaf undersides."
    },
    "Tomato___Target_Spot": {
        "symptoms": "Brown circular lesions with target-like rings.",
        "cause": "Fungal infection caused by Corynespora cassiicola.",
        "treatment": "Remove infected leaves and apply fungicide.",
        "prevention": "Improve airflow and avoid leaf wetness."
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "symptoms": "Yellow curled leaves and stunted plant growth.",
        "cause": "Viral disease spread by whiteflies.",
        "treatment": "Remove infected plants and control whiteflies.",
        "prevention": "Use resistant varieties and insect-proof netting."
    },
    "Tomato___Tomato_mosaic_virus": {
        "symptoms": "Mosaic pattern, curling, and distorted leaves.",
        "cause": "Viral infection spread by contact and tools.",
        "treatment": "Remove infected plants. No direct cure is available.",
        "prevention": "Sanitize tools and use disease-free seeds."
    },
    "Tomato___healthy": {
        "symptoms": "No disease symptoms detected.",
        "cause": "Healthy leaf condition.",
        "treatment": "No treatment required.",
        "prevention": "Continue regular monitoring and good crop care."
    },
}


def clean_label(label):
    return label.replace("___", " - ").replace("_", " ")


def get_model_image_size(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]

    height = shape[1] if len(shape) > 1 else None
    width = shape[2] if len(shape) > 2 else None

    if height is None or width is None:
        return DEFAULT_IMAGE_SIZE

    return (int(width), int(height))


def prepare_image(uploaded_image, image_size):
    image = Image.open(uploaded_image).convert("RGB")
    resized_image = image.resize(image_size)
    image_array = np.array(resized_image).astype("float32")
    image_array = np.expand_dims(image_array, axis=0)
    return image, image_array


def predict(uploaded_image, model, class_names, image_size):
    original_image, image_array = prepare_image(uploaded_image, image_size)
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions) * 100)
    predicted_class = class_names[predicted_index]

    top_indices = np.argsort(predictions)[-5:][::-1]
    top_predictions = [
        {
            "class": class_names[index],
            "confidence": float(predictions[index] * 100)
        }
        for index in top_indices
    ]

    return original_image, predicted_class, confidence, top_predictions


def analyze_image_quality(image):
    grayscale = image.convert("L")
    stat = ImageStat.Stat(grayscale)

    brightness = stat.mean[0]
    contrast = stat.stddev[0]

    arr = np.array(grayscale).astype("float32")
    horizontal_diff = np.abs(np.diff(arr, axis=1)).mean()
    vertical_diff = np.abs(np.diff(arr, axis=0)).mean()
    sharpness = float((horizontal_diff + vertical_diff) / 2)

    warnings = []

    if brightness < 45:
        warnings.append("The image looks dark. Use better lighting for reliable prediction.")
    if brightness > 220:
        warnings.append("The image looks too bright. Avoid strong glare.")
    if contrast < 25:
        warnings.append("The image has low contrast. Use a clearer leaf image.")
    if sharpness < 6:
        warnings.append("The image may be blurry. Upload a sharper photo.")

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "warnings": warnings
    }


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def make_gradcam_heatmap(image_array, model, last_conv_layer_name, predicted_index):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_array)
        class_channel = predictions[:, predicted_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    max_value = tf.math.reduce_max(heatmap)
    if max_value == 0:
        return np.zeros(heatmap.shape)

    heatmap = tf.maximum(heatmap, 0) / max_value
    return np.nan_to_num(heatmap.numpy())


def create_gradcam_overlay(image, image_array, model, class_names, image_size, alpha=0.40):
    last_conv_layer_name = find_last_conv_layer(model)

    if last_conv_layer_name is None:
        return None, None

    predictions = model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]

    heatmap = make_gradcam_heatmap(
        image_array,
        model,
        last_conv_layer_name,
        predicted_index
    )

    display_image = image.resize(image_size)
    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize(image_size)
    heatmap_array = np.array(heatmap_image)

    colored_heatmap = cm.jet(heatmap_array / 255.0)[:, :, :3]
    colored_heatmap = np.uint8(255 * colored_heatmap)

    overlay = np.uint8(
        (1 - alpha) * np.array(display_image) + alpha * colored_heatmap
    )

    return overlay, predicted_class


def get_remedy(predicted_class):
    return REMEDIES.get(predicted_class, {
        "symptoms": "Information not available.",
        "cause": "Information not available.",
        "treatment": "Consult a local agriculture expert.",
        "prevention": "Use clean planting material and monitor plants regularly."
    })


def show_prediction_page(model, class_names):
    st.markdown(
        """
        <div class="page-shell">
            <div class="hero-panel">
                <div class="main-title">Disease Recognition</div>
                <div class="sub-text">
                    Upload a clear plant leaf image and the model will identify the most likely disease,
                    confidence level, and treatment advice.
                </div>
            </div>
        """,
        unsafe_allow_html=True
    )

    image_size = get_model_image_size(model)

    uploaded_image = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is None:
        st.markdown(
            "<div class='upload-hint'>Upload a clear leaf image to start prediction.</div>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    original_image, image_array = prepare_image(uploaded_image, image_size)

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.markdown("<div class='uploaded-image-card'>", unsafe_allow_html=True)
        st.image(original_image, caption="Uploaded Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    quality = analyze_image_quality(original_image)

    with right_col:
        quality_messages = ""
        if quality["warnings"]:
            quality_messages = "".join(
                f"<div class='image-quality-warning'>{warning}</div>"
                for warning in quality["warnings"]
            )
        else:
            quality_messages = "<div class='image-quality-status'>Image quality looks acceptable.</div>"

        st.markdown(
            f"""
            <div class="image-quality-card">
                <h3>Image Quality</h3>
                <div class="image-quality-row"><span>Brightness</span><b>{quality['brightness']:.2f}</b></div>
                <div class="image-quality-row"><span>Contrast</span><b>{quality['contrast']:.2f}</b></div>
                <div class="image-quality-row"><span>Sharpness</span><b>{quality['sharpness']:.2f}</b></div>
                {quality_messages}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div class='prediction-button-space'></div>", unsafe_allow_html=True)

    if st.button("Predict Disease", type="primary"):
        with st.spinner("Analyzing leaf image..."):
            predictions = model.predict(image_array, verbose=0)[0]
            predicted_index = int(np.argmax(predictions))
            confidence = float(np.max(predictions) * 100)
            predicted_class = class_names[predicted_index]
            top_indices = np.argsort(predictions)[-5:][::-1]

        if confidence < CONFIDENCE_LIMIT:
            prediction_message = (
                f"<div class='prediction-low-confidence-card'>Low confidence prediction: {confidence:.2f}%. "
                "Please upload a clearer leaf image or consult an agriculture expert.</div>"
            )
        else:
            prediction_message = (
                f"<div class='prediction-disease-card'>Predicted Disease: {clean_label(predicted_class)}</div>"
            )

        st.markdown(
            f"""
            <div class="prediction-result-card">
                <div class="prediction-result-title">Prediction Result</div>
                {prediction_message}
                <div class="prediction-confidence-card">Confidence: {confidence:.2f}%</div>
                <div class="prediction-confidence-bar-background">
                    <div class="prediction-confidence-bar-fill" style="width: {confidence:.2f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<div class='prediction-table-title'>Top 5 Predictions</div>", unsafe_allow_html=True)
        top_data = []
        for index in top_indices:
            top_data.append({
                "Class": clean_label(class_names[index]),
                "Confidence (%)": round(float(predictions[index] * 100), 2)
            })

        st.dataframe(pd.DataFrame(top_data), use_container_width=True)

        remedy = get_remedy(predicted_class)

        st.markdown("<div class='disease-advisory-title'>Disease Advisory</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="disease-advisory-card">
            <b>Symptoms:</b> {remedy["symptoms"]}<br><br>
            <b>Cause:</b> {remedy["cause"]}<br><br>
            <b>Treatment:</b> {remedy["treatment"]}<br><br>
            <b>Prevention:</b> {remedy["prevention"]}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<div class='gradcam-title'>Grad-CAM Explainability</div>", unsafe_allow_html=True)
        overlay, gradcam_class = create_gradcam_overlay(
            original_image,
            image_array,
            model,
            class_names,
            image_size
        )

        if overlay is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.image(original_image, caption="Original Image", use_container_width=True)
            with col2:
                st.image(
                    overlay,
                    caption="Grad-CAM Highlighted Region",
                    use_container_width=True
                )
            st.markdown(
                "<div class='gradcam-note'>The highlighted region shows the part of the leaf that influenced the model prediction.</div>",
                unsafe_allow_html=True
            )
        else:
            st.warning("Grad-CAM is not available because no convolution layer was found in the model.")

    st.markdown("</div>", unsafe_allow_html=True)



