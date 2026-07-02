import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="Photo Editor", layout="wide")

st.title("📸 Photo Editor using OpenCV")
st.write("Upload an image and apply different editing effects.")

# -------------------------------
# Upload Image
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)

    # -------------------------------
    # Sidebar Controls
    # -------------------------------

    st.sidebar.header("Resize")

    width = st.sidebar.slider(
        "Width",
        100,
        1500,
        image.shape[1]
    )

    height = st.sidebar.slider(
        "Height",
        100,
        1500,
        image.shape[0]
    )

    st.sidebar.header("Adjustments")

    brightness = st.sidebar.slider(
        "Brightness",
        -100,
        100,
        0
    )

    contrast = st.sidebar.slider(
        "Contrast",
        0.5,
        3.0,
        1.0
    )

    st.sidebar.header("Filters")

    grayscale = st.sidebar.checkbox("Grayscale")
    blur = st.sidebar.checkbox("Blur")
    warm = st.sidebar.checkbox("Warm Filter")
    portrait = st.sidebar.checkbox("Portrait Background Blur")
    sharpen = st.sidebar.checkbox("Sharpen")

    # -------------------------------
    # Editing Starts
    # -------------------------------

    edited = cv2.resize(image, (width, height))

    edited = cv2.convertScaleAbs(
        edited,
        alpha=contrast,
        beta=brightness
    )

    # Blur
    if blur:
        edited = cv2.GaussianBlur(
            edited,
            (15, 15),
            0
        )

    # Warm Filter
    if warm:

        edited = edited.copy()

        edited[:, :, 2] = cv2.add(
            edited[:, :, 2],
            30
        )

        edited[:, :, 1] = cv2.add(
            edited[:, :, 1],
            10
        )

    # Portrait Background Blur
    if portrait:

        gray = cv2.cvtColor(
            edited,
            cv2.COLOR_RGB2GRAY
        )

        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5
        )

        blurred = cv2.GaussianBlur(
            edited,
            (45, 45),
            0
        )

        result = blurred.copy()

        for (x, y, w, h) in faces:
            result[y:y+h, x:x+w] = edited[y:y+h, x:x+w]

        edited = result

    # Sharpen
    if sharpen:

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        edited = cv2.filter2D(
            edited,
            -1,
            kernel
        )

    # Grayscale
    if grayscale:

        edited = cv2.cvtColor(
            edited,
            cv2.COLOR_RGB2GRAY
        )

    # -------------------------------
    # Display Images
    # -------------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            width="stretch"
        )

    with col2:
        st.subheader("Edited Image")
        st.image(
            edited,
            width="stretch",
            clamp=True
        )

    # -------------------------------
    # Download
    # -------------------------------

    if len(edited.shape) == 2:
        output = Image.fromarray(edited)
    else:
        output = Image.fromarray(edited)

    buffer = io.BytesIO()
    output.save(buffer, format="PNG")

    st.download_button(
        label="📥 Download Edited Image",
        data=buffer.getvalue(),
        file_name="edited_image.png",
        mime="image/png"
    )