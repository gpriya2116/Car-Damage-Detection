
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
from datetime import datetime
import io

# -----------------------------------
# PROJECT CONFIGURATION
# -----------------------------------


from pathlib import Path
from ultralytics import YOLO

# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Model file location

# Model file location
MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "classify"
    / "outputs"
    / "car_damage_model-2"
    / "weights"
    / "best.pt"
)


# Load trained model
if MODEL_PATH.exists():
    model = YOLO(str(MODEL_PATH))
    st.success("AI Model loaded successfully!")
else:
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.stop()



# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Car Damage Detection System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #38BDF8;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #CBD5E1;
    margin-bottom: 30px;
}

.result-box {
    background-color: #1E293B;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    margin-top: 40px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

@st.cache_resource
def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    return YOLO(str(model_path))


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
    '<div class="main-title">🚗 Car Damage Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered vehicle damage classification using YOLOv8'
    '</div>',
    unsafe_allow_html=True
)

# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:
    st.title("🚘 Project Information")

    st.write("**Project:** Car Damage Detection")

    st.write("**Model:** YOLOv8 Classification")

    st.write("**Framework:** Ultralytics")

    st.write("**Interface:** Streamlit")

    st.divider()

    st.info(
        "Upload a car image to identify its predicted damage category."
    )

    st.caption("Developed using Deep Learning and Computer Vision.")

# -----------------------------------
# MODEL INITIALIZATION
# -----------------------------------

try:
    model = load_model(MODEL_PATH)
    st.success("AI Model loaded successfully!")

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()

# -----------------------------------
# IMAGE UPLOAD
# -----------------------------------

st.subheader("📤 Upload Car Image")

uploaded_file = st.file_uploader(
    "Choose a car image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    # Display uploaded image
    with col1:
        st.markdown("### Original Car Image")

        st.image(
            image,
            caption="Uploaded Vehicle Image",
            width="stretch"
        )

    # -----------------------------------
    # PREDICTION
    # -----------------------------------

    with st.spinner("Analyzing car image... Please wait."):

        results = model.predict(
            source=image,
            verbose=False
        )

        result = results[0]

        if result.probs is None:
            st.error(
                "Classification probabilities are unavailable."
            )
            st.stop()

        probabilities = (
            result.probs.data.cpu().numpy()
        )

        predicted_index = int(np.argmax(probabilities))

        predicted_class = model.names[predicted_index]

        confidence = float(
            probabilities[predicted_index]
        )

    # -----------------------------------
    # PREDICTION RESULT
    # -----------------------------------

    with col2:

        st.markdown("### 🔍 Prediction Result")

        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.markdown("**Predicted Category**")

        st.subheader(f"🚘 {predicted_class}")

        st.metric(
            "Prediction Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    # -----------------------------------
    # TOP 5 PREDICTIONS
    # -----------------------------------

    st.divider()

    st.subheader("📊 Top 5 Prediction Results")

    top_indices = np.argsort(probabilities)[::-1][:5]

    prediction_data = []

    for index in top_indices:

        prediction_data.append({
            "Damage Category": model.names[int(index)],
            "Confidence (%)": round(
                float(probabilities[index]) * 100, 2
            )
        })

    prediction_df = pd.DataFrame(prediction_data)

    st.dataframe(
        prediction_df,
        hide_index=True,
        width="stretch"
    )

    # -----------------------------------
    # CONFIDENCE CHART
    # -----------------------------------

    st.subheader("📈 Confidence Score Visualization")

    chart_df = prediction_df.set_index(
        "Damage Category"
    )

    st.bar_chart(
        chart_df["Confidence (%)"]
    )

    # -----------------------------------
    # DOWNLOAD REPORT
    # -----------------------------------

    st.divider()

    st.subheader("📄 Download Prediction Report")

    report = f"""
CAR DAMAGE DETECTION SYSTEM
================================

Date: {datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

Image Name: {uploaded_file.name}

Predicted Damage Category: {predicted_class}

Prediction Confidence: {confidence * 100:.2f}%

TOP 5 PREDICTIONS
================================

{prediction_df.to_string(index=False)}

================================
Model: YOLOv8 Classification

Note: This is an AI-generated classification
and should not be treated as a professional
vehicle damage assessment.
"""

    st.download_button(
        label="⬇️ Download Prediction Report",
        data=report,
        file_name="car_damage_report.txt",
        mime="text/plain"
    )

# -----------------------------------
# FOOTER
# -----------------------------------

else:

    st.info(
        "👆 Upload a car image to start damage detection."
    )

st.markdown(
    '<div class="footer">'
    'Car Damage Detection System | Powered by YOLOv8 and Streamlit'
    '</div>',
    unsafe_allow_html=True
)
