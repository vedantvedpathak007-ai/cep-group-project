import cv2
from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes([
    "plastic bottle",
    "plastic pen",
    "pen",
    "eyeglasses",
    "glasses",
    "plastic bag",
    "plastic wrapper",
    "plastic container",
    "plastic cup",
    "plastic cap",
    "plastic box",
    "plastic comb"
])

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Set to True to also check a 90-degree rotated view when nothing is found (slower on CPU)
check_rotated = True
print("YOLO-World running! Press 'r' to toggle angle check, 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    # Primary detection with Test-Time Augmentation (multi-scale + flip)
    results = model.predict(frame, conf=0.20, imgsz=640, augment=True, verbose=False)
    annotated = results[0].plot()

    # Fallback: if nothing detected at normal angle, check a 90-degree rotated view
    if check_rotated and len(results[0].boxes) == 0:
        rot_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        rot_results = model.predict(rot_frame, conf=0.20, imgsz=640, verbose=False)
        if len(rot_results[0].boxes) > 0:
            rot_annotated = rot_results[0].plot()
            annotated = cv2.rotate(rot_annotated, cv2.ROTATE_90_COUNTERCLOCKWISE)

    cv2.imshow("Live Custom Plastic Detection (Multi-Angle)", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        check_rotated = not check_rotated
        print("Rotated fallback:", check_rotated)

cap.release()
cv2.destroyAllWindows()
