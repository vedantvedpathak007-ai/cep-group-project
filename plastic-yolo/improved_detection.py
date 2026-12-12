import cv2

#CLAHE preprocessing block (optional)
USE_CLAHE = False  # Set to True to enable CLAHE preprocessing

if USE_CLAHE:
    #Convert to grayscale for CLAHE processing gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    #Apply CLAHE with clip limit of2.0 and8x8 grid size clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        processed_frame = clahe.apply(gray_frame)
    #Convert back to BGR for YOLO model (which expects3-channel images)
        process_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2BGR)
    #Use the processed frame for inference if desired frame = processed_bgr ```
