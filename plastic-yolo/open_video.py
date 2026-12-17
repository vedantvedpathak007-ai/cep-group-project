import cv2

cap = cv2.VideoCapture("C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4")
print("Opened:", cap.isOpened())
if cap.isOpened():
    ret, frame = cap.read()
    print("Read frame:", ret)
    if ret:
        print("Frame shape:", frame.shape)
    cap.release()