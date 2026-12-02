import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(page_title="Intel Scene Classifier",page_icon='🖼️')
st.title("🖼️ Intel Image Classifier")
st.write("Upload a scene photo: 🏢 buildings, 🌲forest,🧊 glacier,⛰️ mountain,🌊 sea or 🛣️street.")

@st.cache_resource
def load_model():
    return YOLO("best (1).pt")

model = load_model()

file = st.file_uploader("📤 Choose an image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width="stretch")

    r = model(img, verbose=False)[0]
    probs = r.probs.data.tolist()
    top = r.probs.top1

    st.success(f"Prediction: **{r.names[top]}** ({probs[top]*100:.1f}%)")
    st.bar_chart({r.names[i]: p for i, p in enumerate(probs)})

