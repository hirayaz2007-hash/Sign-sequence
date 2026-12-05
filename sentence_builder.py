import cv2
import numpy as np
from tf_keras.models import load_model

model = load_model("keras_model.h5", compile=False)
labels = [line.strip().split(" ", 1)[1] for line in open("labels.txt")]

CONFIDENCE_LIMIT = 0.80   # accept a sign only if the model is at least 80% sure
HOLD_NEEDED = 4           # same sign this many checks in a row

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

sentence = []
scores = [0.0] * len(labels)
current = "Loading..."
hold_count = 0
last_label = ""
last_added = ""
frame_count = 0

while True:
    success, frame = camera.read()
    if not success:
        print("Camera is not working")
        break

    frame = cv2.flip(frame, 1)            # mirror, like Teachable Machine
    h, w = frame.shape[:2]
    side = min(h, w)
    x1 = (w - side) // 2
    square = frame[:, x1:x1 + side]       # center square, like Teachable Machine

    frame_count += 1
    if frame_count % 5 == 0:
        image = cv2.resize(square, (224, 224))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
        image = (image / 127.5) - 1

        prediction = model(image, training=False).numpy()[0]
        scores = prediction
        index = int(np.argmax(prediction))
        confidence = prediction[index]
        label = labels[index]

        if confidence >= CONFIDENCE_LIMIT:
            current = f"{label} ({confidence * 100:.0f}%)"
            if label == last_label:
                hold_count += 1
            else:
                hold_count = 1
            last_label = label

            if label == "No Sign":
                last_added = ""
            elif hold_count >= HOLD_NEEDED and label != last_added:
                sentence.append(label)
                last_added = label
        else:
            current = "Not sure..."
            hold_count = 0
            last_label = ""

    # Draw the area the model can see
    cv2.rectangle(frame, (x1, 0), (x1 + side, h - 1), (255, 255, 0), 1)

    # Show the percentage of every sign
    for i, name in enumerate(labels):
        cv2.putText(frame, f"{name}: {scores[i] * 100:.0f}%", (10, 70 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(frame, current, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, " ".join(sentence), (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imshow("Sign Sequence", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("u") and sentence:
        sentence.pop()
    elif key == ord("c"):
        sentence = []

camera.release()
cv2.destroyAllWindows()