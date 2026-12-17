import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Object Detection", layout="centered")

st.title("YOLO Object Detection App")
st.write("Upload an image and let the YOLOv5 model detect objects in it.")

# Load YOLOv5su model from Ultralytics
@st.cache_resource
def load_model():
    return YOLO("yolov5su.pt")

model = load_model()

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Objects"):
        with st.spinner("Detecting..."):
            results = model(img)
            annotated_bgr = results[0].plot()
            detected_img = Image.fromarray(annotated_bgr[:, :, ::-1])

            st.image(detected_img, caption="Detected Objects", use_container_width=True)
            st.success("Done!")