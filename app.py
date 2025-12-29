import streamlit as st
import numpy as np
import cv2
from cartoonify import cartoonify_image

st.set_page_config(page_title="Cartoonify Yourself", page_icon="🎨")
st.title("🎨 Cartoonify Yourself")
st.write("Upload an image and see the cartoon version instantly!")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)  # BGR format

    # Show original image
    st.image(img, channels="BGR", caption="Original Image", use_column_width=True)

    # Cartoonify
    cartoon = cartoonify_image(img)

    # Show cartoon image
    st.image(cartoon, channels="BGR", caption="Cartoonified Image", use_column_width=True)

    # Save cartoon image
    save_path = "cartoon_output.png"
    cv2.imwrite(save_path, cartoon)
    st.success(f"✅ Cartoon image saved as {save_path}")
