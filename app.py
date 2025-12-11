import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# PAGE CONFIG
st.set_page_config(page_title="Marine Vision System - Ved Suvariya", page_icon="🚢", layout="wide")

# SIDEBAR
st.sidebar.title("🤖 Robot Control Unit")
st.sidebar.info("System Status: ONLINE")
confidence = st.sidebar.slider("Rust Detection Sensitivity", 0.0, 1.0, 0.25)

# MAIN TITLE
st.title("🚢 Autonomous Hull Inspection System")
st.markdown("**Project:** Real-time Biofouling & Corrosion Segmentation for Hull Cleaning Robots")
st.markdown("---")

# LOAD THE MODEL
try:
    model = YOLO('best.pt')  # This loads your downloaded brain
except Exception as e:
    st.error(f"⚠️ Error loading model: {e}. Make sure 'best.pt' is in the same folder as this script!")
    st.stop()

# UPLOAD IMAGE
uploaded_file = st.file_uploader("Upload Inspection Image", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    # --- THE FIX IS HERE ---
    # We force the image to convert to RGB (3 channels) to fix the "4 channels" error
    image = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(image)

    # RUN THE AI
    results = model(img_array, conf=confidence)

    # VISUALIZE
    res_plotted = results[0].plot() # Draws the segmentation polygons

    # CALCULATE RUST AREA (The Business Value)
    rust_area = 0
    if results[0].masks is not None:
        for mask in results[0].masks.xy:
            rust_area += len(mask)
    
    # Fake a severity percentage based on pixels
    severity = min(int(rust_area / 5), 100)

    # DISPLAY DASHBOARD
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Live Vision Feed")
        st.image(res_plotted, channels="RGB", use_container_width=True)

    with col2:
        st.subheader("Damage Report")
        st.metric("Corrosion Severity", f"{severity}%")
        
        if severity > 50:
            st.error("CRITICAL DAMAGE")
            st.write("Action: High-Pressure Jet")
        elif severity > 10:
            st.warning("Moderate Rust")
            st.write("Action: Standard Cleaning")
        else:
            st.success("Hull Nominal")
            st.write("Action: None")