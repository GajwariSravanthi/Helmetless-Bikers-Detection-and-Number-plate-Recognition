import hashlib
import os

import cv2 as cv
import numpy as np
import streamlit as st

from detector import (
    analyze_image,
    detect_bike_only,
    detect_helmet_only,
    load_models,
    load_ocr_engine,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Number Plate Detection without Helmet",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        padding: 1rem 1.4rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .hero-sub {
        color: #cbd5e1;
        margin-top: 0.25rem;
        margin-bottom: 0;
        font-size: 0.95rem;
    }
    .plate-badge {
        display: inline-block;
        padding: 0.45rem 1rem;
        border-radius: 8px;
        background: #fef08a;
        color: #111827;
        border: 2px solid #111827;
        font-family: monospace;
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: 0.08em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models():
    return load_models(BASE_DIR)


@st.cache_resource
def get_ocr():
    return load_ocr_engine()


st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🏍️ Number Plate Detection without Helmet</div>
        <div class="hero-sub">Two-Stage YOLOv3 (OpenCV DNN) + Automated License Plate Localization &amp; OCR</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    with st.spinner("Loading YOLOv3 and OCR models..."):
        models = get_models()
        ocr_engine = get_ocr()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Copy your `Models/` and `yolov3model/` folders into this project directory locally, "
        "or set `YOLO_WEIGHTS_URL` and `HELMET_WEIGHTS_URL` in Streamlit Secrets for cloud deployment."
    )
    st.stop()

# -----------------------------
# Image Input & Settings
# -----------------------------
uploaded = st.file_uploader("Upload a motorbike image", type=["jpg", "jpeg", "png"])

with st.expander("⚙️ Detection Settings", expanded=False):
    helmet_conf_thr = st.slider(
        "Helmet Confidence Threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.90,
        step=0.05,
        help="Minimum YOLOv3 confidence required to classify a rider as wearing a helmet.",
    )

image_bgr = None
image_name = None
image_key = None

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    image_bgr = cv.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv.IMREAD_COLOR)
    image_name = uploaded.name
    image_key = hashlib.md5(raw_bytes).hexdigest()

# Reset stage outputs when a different image is chosen
if st.session_state.get("current_image_key") != image_key:
    st.session_state["current_image_key"] = image_key
    st.session_state["stage1"] = None
    st.session_state["stage2"] = None
    st.session_state["log_lines"] = []

if image_bgr is None:
    st.info("Upload a motorbike image (`JPG`, `JPEG`, or `PNG`) to begin.")
    st.stop()

# -----------------------------
# Step Controls
# -----------------------------
b1, b2, b3 = st.columns(3)
with b1:
    run_stage1 = st.button("1️⃣ Detect Motor Bike & Person", use_container_width=True)
with b2:
    run_stage2 = st.button("2️⃣ Detect Helmet & Number Plate", use_container_width=True)
with b3:
    run_full = st.button("⚡ Run Full Pipeline", type="primary", use_container_width=True)

if run_stage1:
    with st.spinner("Detecting motorbike & person..."):
        s1 = detect_bike_only(image_bgr, models)
        st.session_state["stage1"] = s1
        st.session_state["stage2"] = None
        if s1["bike_detected"]:
            st.session_state["log_lines"] = [
                f"File: {image_name}",
                "Stage 1: Motorbike & Person detected.",
            ]
        else:
            st.session_state["log_lines"] = [
                f"File: {image_name}",
                "Stage 1: Person & Motor bike not detected in uploaded image.",
            ]

if run_stage2:
    s1 = st.session_state.get("stage1")
    if s1 is None:
        st.warning("Run '1️⃣ Detect Motor Bike & Person' first (or click '⚡ Run Full Pipeline').")
    elif not s1["bike_detected"]:
        st.error("Person & Motor bike not detected in uploaded image.")
    else:
        with st.spinner("Detecting helmet & reading license plate..."):
            s2 = detect_helmet_only(image_bgr, models, ocr_engine, helmet_conf_threshold=helmet_conf_thr)
            st.session_state["stage2"] = s2
            logs = [f"File: {image_name}", "Stage 1: Motorbike & Person detected."]
            if s2["helmet_detected"]:
                logs.append(f"Stage 2: Helmet detected (conf: {s2['helmet_conf']:.2f}).")
            else:
                logs.append("Stage 2: Helmet Not detected.")
                if s2["plate_text"]:
                    logs.append(f"Number plate detected as {s2['plate_text']} (OCR: {s2['ocr_info']})")
                else:
                    logs.append(s2["ocr_info"])
            logs.append(f"Inference time: {s2['inference_ms']:.2f} ms")
            st.session_state["log_lines"] = logs

if run_full:
    with st.spinner("Running full detection & OCR pipeline..."):
        res = analyze_image(image_bgr, models, ocr_engine, helmet_conf_threshold=helmet_conf_thr)
        st.session_state["stage1"] = {
            "bike_detected": res["bike_detected"],
            "bike_image": res["bike_image"],
        }
        if res["bike_detected"]:
            st.session_state["stage2"] = {
                "helmet_detected": res["helmet_detected"],
                "helmet_conf": res["helmet_conf"],
                "plate_text": res["plate_text"],
                "ocr_info": res["ocr_info"],
                "plate_crop": res["plate_crop"],
                "inference_ms": res["inference_ms"],
                "result_image": res["result_image"],
            }
            logs = [f"File: {image_name}", "Stage 1: Motorbike & Person detected."]
            if res["helmet_detected"]:
                logs.append(f"Stage 2: Helmet detected (conf: {res['helmet_conf']:.2f}).")
            else:
                logs.append("Stage 2: Helmet Not detected.")
                if res["plate_text"]:
                    logs.append(f"Number plate detected as {res['plate_text']} (OCR: {res['ocr_info']})")
                else:
                    logs.append(res["ocr_info"])
            logs.append(f"Inference time: {res['inference_ms']:.2f} ms")
            st.session_state["log_lines"] = logs
        else:
            st.session_state["stage2"] = None
            st.session_state["log_lines"] = [
                f"File: {image_name}",
                "Stage 1: Person & Motor bike not detected in uploaded image.",
            ]

# -----------------------------
# KPI Summary Bar
# -----------------------------
s1 = st.session_state.get("stage1")
s2 = st.session_state.get("stage2")

if s1 is not None:
    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Motorbike & Rider", "Detected" if s1["bike_detected"] else "Not Detected")
    with k2:
        if s2 is None:
            st.metric("Helmet Status", "Pending")
        else:
            st.metric("Helmet Status", "Compliant" if s2["helmet_detected"] else "Violation")
    with k3:
        plate_val = s2["plate_text"] if (s2 and s2["plate_text"]) else "N/A"
        st.metric("Number Plate", plate_val)
    with k4:
        inf_val = f"{s2['inference_ms']:.1f} ms" if s2 else "—"
        st.metric("Inference Time", inf_val)

# -----------------------------
# 3-Panel Visual Display
# -----------------------------
st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Original Image")
    st.image(image_bgr, channels="BGR", use_container_width=True)

with col2:
    st.subheader("Stage 1: Bike & Rider")
    if s1 is not None:
        st.image(s1["bike_image"], channels="BGR", use_container_width=True)
    else:
        st.info("Click '1️⃣ Detect Motor Bike & Person' or '⚡ Run Full Pipeline'.")

with col3:
    st.subheader("Stage 2: Helmet & Plate")
    if s2 is not None:
        st.image(s2["result_image"], channels="BGR", use_container_width=True)
        ok, buf = cv.imencode(".png", s2["result_image"])
        if ok:
            st.download_button(
                "⬇️ Download Output Image",
                data=buf.tobytes(),
                file_name=f"detected_{image_name or 'output'}.png",
                mime="image/png",
                use_container_width=True,
            )
    else:
        st.info("Waiting for helmet detection...")

# -----------------------------
# Violation Highlight & Plate Crop
# -----------------------------
if s2 is not None:
    if s2["helmet_detected"]:
        st.success(f"Helmet Detected! (Confidence: {s2['helmet_conf']:.2f} | Inference: {s2['inference_ms']:.1f} ms)")
    else:
        st.error(f"Violation: Helmet Not Detected! (Inference: {s2['inference_ms']:.1f} ms)")
        if s2["plate_text"]:
            p_col1, p_col2 = st.columns([1, 2])
            with p_col1:
                if s2.get("plate_crop") is not None and s2["plate_crop"].size > 0:
                    st.image(s2["plate_crop"], caption="Extracted Plate Region", channels="BGR", use_container_width=True)
            with p_col2:
                st.markdown("**Detected License Plate Number:**")
                st.markdown(f'<div class="plate-badge">{s2["plate_text"]}</div>', unsafe_allow_html=True)
                st.caption(f"OCR Engine: {s2['ocr_info']}")
        else:
            st.info(s2["ocr_info"])
elif s1 is not None and not s1["bike_detected"]:
    st.warning("Person & Motor bike not detected in uploaded image.")

if st.session_state.get("log_lines"):
    with st.expander("📋 Detection Log", expanded=True):
        st.code("\n".join(st.session_state["log_lines"]), language="text")
