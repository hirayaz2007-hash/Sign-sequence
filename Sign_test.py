import cv2
import numpy as np
from tf_keras.models import load_model

model = load_model("keras_model.h5", compile=False)
labels = [line.strip().split(" ", 1)[1] for line in open("labels.txt")]

camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()
    if not success:
        print("Camera is not working")
        break

    # Prepare the image the way Teachable Machine expects
    image = cv2.resize(frame, (224, 224))
    image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
    image = (image / 127.5) - 1

    # Predict
    prediction = model.predict(image, verbose=0)
    index = np.argmax(prediction)
    confidence = prediction[0][index]

    text = f"{labels[index]} ({confidence * 100:.0f}%)"
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Sign Sequence", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()