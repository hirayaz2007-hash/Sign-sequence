import cv2

camera = cv2.VideoCapture(0)   # 0 = your laptop webcam

while True:
    success, frame = camera.read()
    if not success:
        print("Camera is not working")
        break

    cv2.imshow("Sign Sequence", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):   # press q to quit
        break

camera.release()
cv2.destroyAllWindows()