"""
Simple Streamlit Application for Visual Product Similarity Search.
"""

import io
import requests
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Image Similarity Search", page_icon="🖼️", layout="wide")
st.title("🖼️ Visual Product Similarity Search")

API_URL = "http://127.0.0.1:8000/recommend"

top_k = st.sidebar.slider("Top-K Similar Products", 1, 10, 5)
uploaded_file = st.file_uploader("Upload product image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file:
    col1, col2 = st.columns([1, 2])
    img = Image.open(uploaded_file).convert("RGB")
    
    with col1:
        st.subheader("Uploaded Image")
        st.image(img, use_container_width=True)

    with col2:
        st.subheader("Top Visually Similar Recommendations")
        with st.spinner("Analyzing image features..."):
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="JPEG")
            img_bytes.seek(0)
            
            try:
                response = requests.post(API_URL, files={"file": ("image.jpg", img_bytes, "image/jpeg")}, params={"top_k": top_k})
                if response.status_code == 200:
                    data = response.json()
                    st.write(f"**Predicted Category:** `{data.get('predicted_category')}`")
                    
                    results = data.get("results", [])
                    cols = st.columns(min(3, len(results)))
                    for idx, item in enumerate(results):
                        with cols[idx % len(cols)]:
                            st.image(item["image_path"], use_container_width=True)
                            st.success(f"{item['similarity_score']}% Match")
                            st.caption(f"Category: {item['category']}")
                else:
                    st.error("Error communicating with API backend.")
            except Exception:
                st.error("Failed to connect to FastAPI server at http://127.0.0.1:8000. Please start uvicorn server.")
else:
    st.info("👈 Upload an image file from the sidebar to find visually similar items.")
