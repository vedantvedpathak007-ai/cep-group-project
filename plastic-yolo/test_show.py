import cv2
import time

# Test webcam display using DirectShow backend (often works on Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Cannot open webcam")
else:
    print("Webcam opened")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break
        cv2.imshow('Webcam Test', frame)
        # Print a dot each second to see progress
        if int(time.time()) % 5 == 0:
            print(".")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting test")
            break
    cap.release()
    cv2.destroyAllWindows()