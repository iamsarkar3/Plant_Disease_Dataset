import streamlit as st


ABOUT_HTML = """
<div class="page-shell about-page">
<div class="hero-panel about-hero">
<div class="main-title">About The Project</div>
<div class="sub-text">
This plant disease detection system identifies crop leaf diseases from uploaded images
and explains the result with confidence score, image quality checks, top predictions,
Grad-CAM visual explanation, and practical treatment guidance.
</div>
</div>

<div class="about-intro-grid">
<div class="about-summary-card">
<h3>Project Aim</h3>
<p>
The main aim of this project is to support farmers, students, and agriculture workers
by detecting plant leaf diseases at an early stage. A user can upload a clear leaf photo,
and the trained deep learning model predicts whether the plant is healthy or affected
by a known disease.
</p>
<p>
The app is designed as more than a simple classifier. It also explains how reliable the
prediction is, highlights the important leaf region, and gives useful crop-care advice.
</p>
</div>

<div class="about-stats-panel">
<div class="about-stat"><span>Dataset</span><b>87K+</b><small>leaf images</small></div>
<div class="about-stat"><span>Classes</span><b>38</b><small>disease and healthy labels</small></div>
<div class="about-stat"><span>Model</span><b>CNN</b><small>TensorFlow / Keras</small></div>
<div class="about-stat"><span>Accuracy</span><b>92.76%</b><small>validation result</small></div>
</div>
</div>

<div class="section-card about-section">
<h3>Why This Project Is Useful</h3>
<p>
Plant diseases can reduce crop quality and yield if they are not detected early. Many
diseases show visible symptoms on leaves, such as spots, rust marks, mildew texture,
yellowing, curling, or blight patterns. This project uses those visual patterns to provide
a fast first-level diagnosis from a leaf image.
</p>
<p>
The system can be helpful in academic demonstrations, smart agriculture projects, and
practical field support. It gives users a quick result while also reminding them to use
clear images and consult experts when confidence is low.
</p>
</div>

<div class="section-card about-section">
<h3>How The System Predicts Disease</h3>
<p>
The prediction process starts when the user uploads a leaf image. The application opens
the image, converts it into RGB format, resizes it to the input size expected by the model,
and changes it into a numerical array. This array is passed to the trained CNN model,
which returns probability scores for all 38 plant classes. The class with the highest
probability becomes the final result.
</p>
</div>

<div class="workflow-diagram" aria-label="Plant disease prediction workflow">
<div class="workflow-step">
<div class="workflow-number">1</div>
<h4>Upload Leaf</h4>
<p>User uploads a clear JPG or PNG image of a plant leaf.</p>
</div>
<div class="workflow-arrow">&rarr;</div>
<div class="workflow-step">
<div class="workflow-number">2</div>
<h4>Preprocess</h4>
<p>Image is converted to RGB, resized, and transformed into an array.</p>
</div>
<div class="workflow-arrow">&rarr;</div>
<div class="workflow-step">
<div class="workflow-number">3</div>
<h4>CNN Model</h4>
<p>The trained Keras model reads visual disease patterns from the leaf.</p>
</div>
<div class="workflow-arrow">&rarr;</div>
<div class="workflow-step">
<div class="workflow-number">4</div>
<h4>Prediction</h4>
<p>The app selects the class with the highest probability score.</p>
</div>
<div class="workflow-arrow">&rarr;</div>
<div class="workflow-step">
<div class="workflow-number">5</div>
<h4>Advice</h4>
<p>Result, confidence, top predictions, Grad-CAM, and remedies are shown.</p>
</div>
</div>

<div class="two-column-info">
<div class="section-card about-section">
<h3>Dataset Details</h3>
<p>
The dataset is organized into training, validation, and testing folders. It contains leaf
images from multiple crops including apple, blueberry, cherry, corn, grape, orange, peach,
bell pepper, potato, raspberry, soybean, squash, strawberry, and tomato.
</p>
<p>
The 38 classes include both healthy leaves and diseased leaves. This helps the model learn
the difference between normal leaf structure and disease symptoms.
</p>
</div>

<div class="section-card about-section">
<h3>Model Used</h3>
<p>
The application uses a trained TensorFlow/Keras convolutional neural network saved as
<b>models/trained_model.keras</b>. CNN models are suitable for image tasks because they
can learn edges, shapes, colors, textures, spots, and disease marks from image pixels.
</p>
<p>
During prediction, the model produces a probability value for each class. These values are
used to show the final disease name and the top five possible alternatives.
</p>
</div>
</div>

<div class="section-card about-section">
<h3>Confidence, Quality Check, And Explainability</h3>
<p>
The confidence score shows how strongly the model supports its top prediction. If the
confidence is low, the app warns the user to upload a clearer image or verify the result
with an agriculture expert. This is important because blurred images, poor lighting,
background objects, or partial leaves can reduce prediction reliability.
</p>
<p>
The image quality check measures brightness, contrast, and sharpness before prediction.
The Grad-CAM explanation then highlights the leaf area that influenced the CNN decision,
making the result easier to understand and more suitable for a research or college project
presentation.
</p>
</div>

<div class="pipeline-list">
<h3>Complete Project Flow</h3>
<div class="pipeline-row"><b>1. Data Collection</b><span>Plant leaf images are collected and grouped by disease class.</span></div>
<div class="pipeline-row"><b>2. Data Preparation</b><span>Images are arranged into train, validation, and test folders.</span></div>
<div class="pipeline-row"><b>3. Model Training</b><span>The CNN learns visual patterns from labeled plant disease images.</span></div>
<div class="pipeline-row"><b>4. Model Evaluation</b><span>Accuracy, precision, recall, F1-score, and confusion matrix are checked.</span></div>
<div class="pipeline-row"><b>5. Web Application</b><span>Streamlit provides upload, prediction, explanation, and advisory screens.</span></div>
<div class="pipeline-row"><b>6. Final Output</b><span>The user receives disease name, confidence, top predictions, highlighted region, and treatment advice.</span></div>
</div>

<div class="section-card about-section">
<h3>Disease Advisory</h3>
<p>
After prediction, the application displays symptoms, possible cause, treatment, and
prevention tips for the detected class. This makes the project more useful because the
user does not only receive a disease name; they also receive practical next steps for
plant care.
</p>
</div>
</div>
"""


def show_about():
    st.markdown(ABOUT_HTML, unsafe_allow_html=True)
