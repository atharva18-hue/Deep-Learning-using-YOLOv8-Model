import os, time, logging, tempfile
import cv2 as cv
from PIL import Image
import streamlit as st
from ultralytics import YOLO



MODEL_DIR = './runs/detect/train/weights/best.pt'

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

def main():
    # load a model
    global model
    if not os.path.exists(MODEL_DIR):
        st.error(
            f"Model weights not found at '{MODEL_DIR}'. "
            "Train the model first (see README) or place best.pt there."
        )
        st.stop()
    model = YOLO(MODEL_DIR)

    st.sidebar.header("**Animal Classes**")

    class_names = ['Buffalo', 'Elephant', 'Rhino', 'Zebra', "Cheetah", "Fox", "Jaguar", "Tiger", "Lion", "Panda"]

    for animal in class_names:
        st.sidebar.markdown(f"- *{animal.capitalize()}*")

    st.title("Real-time Animal Species Detection")
    st.write("The aim of this project is to develop an efficient computer vision model capable of real-time wildlife detection.")

    # Load image or video
    uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png', 'mp4'])

    if uploaded_file:
        if uploaded_file.type.startswith('image'):
            inference_images(uploaded_file)
        
        if uploaded_file.type.startswith('video'):
            inference_video(uploaded_file)

def inference_images(uploaded_file):
    image = Image.open(uploaded_file)
     # predict the image
    predict = model.predict(image)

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




