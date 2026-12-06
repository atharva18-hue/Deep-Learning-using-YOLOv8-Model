import os, time, logging, tempfile
import cv2 as cv
from PIL import Image, UnidentifiedImageError
import streamlit as st
from ultralytics import YOLO



MODEL_DIR = './runs/detect/train/weights/best.pt'

# Uploads are read fully into memory (videos) or decoded at once (images),
# so cap them before any bytes are consumed — a multi-GB upload would
# otherwise exhaust the server's memory.
MAX_UPLOAD_MB = 100
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# A fresh clone has no logs/ directory, and logging.basicConfig with a
# filename raises FileNotFoundError if the parent directory is missing.
# Create it up front so the app starts instead of crashing on import.
os.makedirs("./logs", exist_ok=True)

logging.basicConfig(
            filename="./logs/log.log", 
            filemode='a', 
            level=logging.INFO, 
            format='%(asctime)s:%(levelname)s:%(name)s:%(message)s'
        )
@st.cache_resource
def load_model():
    """Load the YOLO weights once and reuse them across Streamlit reruns.

    Streamlit re-executes this script on every interaction, so constructing
    YOLO(MODEL_DIR) in main() reloaded the weights on every click — slow
    and wasteful. cache_resource keeps one loaded model for the session.
    """
    return YOLO(MODEL_DIR)


def main():
    # load a model
    global model
    if not os.path.exists(MODEL_DIR):
        st.error(
            f"Model weights not found at '{MODEL_DIR}'. "
            "Train the model first (see README) or place best.pt there."
        )
        st.stop()
    model = load_model()

    st.sidebar.header("**Animal Classes**")

    class_names = ['Buffalo', 'Elephant', 'Rhino', 'Zebra', "Cheetah", "Fox", "Jaguar", "Tiger", "Lion", "Panda"]

    for animal in class_names:
        st.sidebar.markdown(f"- *{animal.capitalize()}*")

    st.title("Real-time Animal Species Detection")
    st.write("The aim of this project is to develop an efficient computer vision model capable of real-time wildlife detection.")

    # Load image or video
    uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png', 'mp4'])

    if uploaded_file:
        # Reject oversized uploads before reading them into memory, and
        # report unsupported types instead of silently doing nothing.
        # uploaded_file.type can be None for some browsers, so guard it.
        mime_type = uploaded_file.type or ""
        if uploaded_file.size > MAX_UPLOAD_BYTES:
            st.error(
                f"File is too large ({uploaded_file.size / (1024 * 1024):.1f} MB). "
                f"Uploads are limited to {MAX_UPLOAD_MB} MB."
            )
        elif mime_type.startswith('image'):
            inference_images(uploaded_file)
        elif mime_type.startswith('video'):
            inference_video(uploaded_file)
        else:
            st.error(
                f"Unsupported file type: {mime_type or 'unknown'}. "
                "Upload a JPG, PNG or MP4 file."
            )

def inference_images(uploaded_file):
    try:
        image = Image.open(uploaded_file)
        # Force the decode now: a corrupt file must fail here with a clear
        # message, not deep inside model.predict.
        image.load()
    except (UnidentifiedImageError, OSError) as e:
        st.error(f"Could not read the uploaded image: {e}")
        logging.warning("Rejected unreadable image upload: %s", e)
        return

    try:
        # predict the image
        predict = model.predict(image)
    except Exception as e:
        st.error(f"Detection failed: {e}")
        logging.exception("Detection failed on uploaded image")
        return

    # model.predict can return an empty list (e.g. an unreadable frame
    # slipped through); indexing predict[0] would raise IndexError.
    if not predict:
        st.error("Detection returned no results.")
        logging.warning("Model returned no predictions for uploaded image")
        return

    # plot boxes
    boxes = predict[0].boxes
    plotted = predict[0].plot()[:, :, ::-1]

    if len(boxes) == 0:
        st.markdown("**No Detection**")

    # open the image.
    st.image(plotted, caption="Detected Image", width=600)
    logging.info("Detected Image")

def inference_video(uploaded_file):
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())
    temp_file.close()

    cap = cv.VideoCapture(temp_file.name)
    if not cap.isOpened():
        st.error("Error opening video file.")
        os.unlink(temp_file.name)
        return

    frame_count = 0
    frame_placeholder = st.empty()
    stop_placeholder = st.button("Stop")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1
            if frame_count % 2 == 0:
                # predict the frame
                predict = model.predict(frame, conf=0.75)
                # plot boxes
                plotted = predict[0].plot()

                # Display the video
                frame_placeholder.image(plotted, channels="BGR", caption="Video Frame")
        
            # Stop playback early if requested.
            if stop_placeholder:
                break
    finally:
        cap.release()
        # Always remove the temporary upload, including when the video
        # plays to the end. Previously it was only deleted via the Stop
        # button, so every fully-watched video leaked a temp file.
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)
    

if __name__=='__main__':
    main()




