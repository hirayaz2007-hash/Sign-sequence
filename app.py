import cv2
import numpy as np
import streamlit as st
from tf_keras.models import load_model

st.set_page_config(page_title="Sign Sequence", layout="centered")
st.title("Sign Sequence")
st.write("AI-based sign language recognition and sentence builder")

CONFIDENCE_LIMIT = 0.80
HOLD_NEEDED = 4

@st.cache_resource
def load_everything():
    model = load_model("keras_model.h5", compile=False)
    labels = [line.strip().split(" ", 1)[1] for line in open("labels.txt")]
    return model, labels

model, labels = load_everything()

# Remember values between button clicks
if "sentence" not in st.session_state:
    st.session_state.sentence = []
if "running" not in st.session_state:
    st.session_state.running = False

# Buttons
col1, col2, col3, col4 = st.columns(4)
if col1.button("Start"):
    st.session_state.running = True
if col2.button("Stop"):
    st.session_state.running = False
if col3.button("Undo"):
    if st.session_state.sentence:
        st.session_state.sentence.pop()
if col4.button("Clear"):
    st.session_state.sentence = []

video_area = st.empty()
sign_area = st.empty()
sentence_area = st.empty()

def show_sentence():
    text = " ".join(st.session_state.sentence)
    sentence_area.subheader("Sentence: " + text)

show_sentence()

if st.session_state.running:
    camera = cv2.VideoCapture(0)
    hold_count = 0
    last_label = ""
    last_added = ""
    frame_count = 0
    current = "Loading..."

    while st.session_state.running:
        success, frame = camera.read()
        if not success:
            st.error("Camera is not working")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        side = min(h, w)
        x1 = (w - side) // 2
        square = frame[:, x1:x1 + side]

        frame_count += 1
        if frame_count % 5 == 0:
            image = cv2.resize(square, (224, 224))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
            image = (image / 127.5) - 1

            prediction = model(image, training=False).numpy()[0]
            index = int(np.argmax(prediction))
            confidence = prediction[index]
            label = labels[index]

            if confidence >= CONFIDENCE_LIMIT:
                current = f"{label} ({confidence * 100:.0f}%)"
                hold_count = hold_count + 1 if label == last_label else 1
                last_label = label

                if label == "No Sign":
                    last_added = ""
                elif hold_count >= HOLD_NEEDED and label != last_added:
                    st.session_state.sentence.append(label)
                    last_added = label
                    show_sentence()
            else:
                current = "Not sure..."
                hold_count = 0
                last_label = ""

            sign_area.info("Detected: " + current)

        cv2.rectangle(frame, (x1, 0), (x1 + side, h - 1), (255, 255, 0), 1)
        video_area.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

    camera.release()