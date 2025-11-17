import streamlit as st
from PIL import Image
from io import BytesIO
import cv2
import tempfile
from face_detection import face_detection

# set page config
st.set_page_config(
    page_title="Face Detection",
    page_icon="🤗",
    layout="centered",
)

st.title("Face Detection")
st.write("Upload an image to detect faces.")

# upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "pgm"])

# handle uploaded file
if uploaded_file is not None:
    file_bytes = uploaded_file.read()

    # show orginal image
    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    st.subheader("Uploaded Image:")
    st.image(image, use_container_width=True)

    if st.button("Detect faces"):
        with st.spinner("Detecting, please wait..."):
            # save the bytes to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                tmp_file.write(file_bytes)
                tmp_path = tmp_file.name  # path to this tmp file

            # call face_detection()
            result_img = face_detection(tmp_path)

            # BGR->RGB
            result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        st.success("Detection completed.")
        st.subheader("Detection result:")
        st.image(result_img, use_container_width=True)
