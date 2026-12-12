# TROUBLESHOOTING GUIDE: WEBCAM NOT DETECTING PLASTIC

If your webcam turns on but you're not seeing grids or detections, follow these steps to diagnose and fix the issue.

## 🔍 STEP 1: WEBCAM BASIC FUNCTIONALITY TEST

First, verify your webcam works with a simple test:

```bash
cd C:\Users\LOQ\Desktop\plastic-yolo
python -c "
import cv2
print('Testing webcam access...')
for i in range(3):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f'Webcam {i}: WORKING - Frame shape: {frame.shape}')
            cap.release()
            break
        else:
            print(f'Webcam {i}: Opens but cannot read frame')
            cap.release()
    else:
        print(f'Webcam {i}: Cannot open')
"
```

**Expected output**: At least one webcam should show "WORKING"

## 🔍 STEP 2: CHECK FOR WEBCAM CONFLICTS

Ensure no other applications are using your webcam:
- Close Zoom, Teams, Skype, Camera app, etc.
- Check Task Manager for background processes using camera
- Disconnect any external webcams if using built-in

## 🔍 STEP 3: TEST WITH SIMPLE DETECTION SCRIPT

If webcam works in step 1, test with a minimal detection script:

```bash
cd C:\Users\LOQ\Desktop\plastic-yolo
python -c "
import cv2
from ultralytics import YOLO
import time

print('Loading YOLO model...')
model = YOLO('yolov8n.pt')  # Using general model for initial test
print('Model loaded')

print('Opening webcam...')
cap = cv2.VideoCapture(0)  # Try index 0 first
if not cap.isOpened():
    print('Failed to open webcam at index 0, trying index 1...')
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print('ERROR: Cannot open any webcam')
    exit()

print('Webcam opened successfully')
print('Starting detection (will run for 10 seconds)...')
print('POINT WEBCAM AT OBJECTS (person, cup, phone, etc.)')
start = time.time()
frame_count = 0
detections_found = 0

while time.time() - start < 10:
    ret, frame = cap.read()
    if not ret:
        print('Warning: Failed to read frame')
        continue
        
    frame_count += 1
    results = model(frame, conf=0.25, verbose=False)
    
    if len(results) > 0 and hasattr(results[0], 'boxes'):
        boxes = results[0].boxes.xyxy.cpu().numpy()
        if len(boxes) > 0:
            detections_found += 1
            if frame_count % 10 == 0:  # Log every 10th frame
                print(f'Frame {frame_count}: {len(boxes)} objects detected')
    
    # Show frame
    annotated = results[0].plot() if len(results) > 0 else frame
    cv2.imshow('Test - Press q to quit', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f'Test complete. Processed {frame_count} frames.')
print(f'Detections found in {detections_found} frames.')
if detections_found > 0:
    print('SUCCESS: Webcam + YOLO is working!')
else:
    print('ISSUE: No detections found. Try:')
    print('  - Better lighting')
    print('  - Different objects (try a cup, phone, book)')
    print('  - Lower confidence threshold (try conf=0.1)')
"
```

## 🔍 STEP 4: ADJUSTED DETECTION PARAMETERS FOR TESTING

If the webcam works but the plastic detection doesn't, try this modified version with more sensitive settings:

```bash
cd C:\Users\LOQ\Desktop\plastic-yolo
python -c "
import cv2
from ultralytics import YOLO
import numpy as np

# MORE SENSITIVE SETTINGS FOR TESTING
CONFIDENCE_THRESHOLD = 0.10   # Much lower to catch weak signals
NMS_THRESHOLD = 0.1          # Lower to prevent suppressing nearby objects
IOU_THRESHOLD = 0.3

print('Loading plastic detection model...')
try:
    model = YOLO('runs/detect/train/weights/best.pt')
    print('Custom plastic model loaded')
except:
    print('Custom model not found, using YOLOv8n')
    model = YOLO('yolov8n.pt')

print('Opening webcam...')
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print('ERROR: Cannot open webcam')
    exit()

print('Webcam opened')
print('Starting enhanced detection...')
print('CONTROLS: q=quit, s=screenshot')
print('Try different plastic items and angles')

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print('Frame capture failed')
        break
        
    frame_count += 1
    
    # Run detection
    results = model(frame, conf=CONFIDENCE_THRESHOLD, iou=NMS_THRESHOLD, verbose=False)
    
    # Process results
    if len(results) > 0 and hasattr(results[0], 'boxes'):
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy().astype(int)
        
        if len(boxes) > 0:
            print(f'Frame {frame_count}: {len(boxes)} detections')
            # Show first few detections
            for i in range(min(3, len(boxes))):
                class_id = int(clss[i])
                conf = confs[i]
                # Handle class names safely
                if hasattr(model, 'names') and class_id < len(model.names):
                    name = model.names[class_id]
                else:
                    name = f'Class_{class_id}'
                print(f'  {name}: {conf:.3f}')
    
    # Display
    if len(results) > 0:
        display = results[0].plot()
    else:
        display = frame
        
    cv2.imshow('Enhanced Detection Test', display)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f'detection_test_{frame_count}.jpg', display)
        print(f'Saved screenshot: detection_test_{frame_count}.jpg')

cap.release()
cv2.destroyAllWindows()
print('Test ended.')
"
```

## 🔍 STEP 5: MANUAL WEBCAM INDEX TESTING

Sometimes webcam indices vary. Try explicitly testing indices 0-2:

```bash
cd C:\Users\LOQ\Desktop\plastic-yolo
for cam_idx in 0 1 2; do
    echo "Testing webcam index $cam_idx:"
    python -c "
import cv2
cap = cv2.VideoCapture($cam_idx)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print('  SUCCESS: Webcam $cam_idx working')
        cap.release()
        exit(0)
    else:
        print('  Webcam $cam_idx opens but no frame')
        cap.release()
else:
    print('  Webcam $cam_idx cannot open')
"
done
```

## 📋 COMMON ISSUES & SOLUTIONS

### Issue: "Failed to capture frame" or MSMF errors
- **Solution**: Try different webcam indices (0, 1, 2)
- **Solution**: Disconnect/reconnect webcam
- **Solution**: Update webcam drivers
- **Solution**: Try using the Microsoft Camera app first to ensure it works

### Issue: Webcam opens but shows black screen
- **Solution**: Close other applications using camera
- **Solution**: Check webcam privacy settings (Windows Settings > Privacy > Camera)

### Issue: No detections even with sensitive settings
- **Solution**: Ensure adequate lighting
- **Solution**: Try different colored/ textured plastic items
- **Solution**: Move items closer to camera
- **Solution**: Try the test video file to verify detection logic works:
  ```bash
  cd C:\Users\LOQ\Desktop\plastic-yolo
  python test_on_video.py
  ```

## 🎯 QUICK VERIFICATION STEPS

1. **Verify webcam works**: Use the simple test in Step 1
2. **Verify YOLO works**: Use the simple detection script in Step 3 (should detect general objects)
3. **Verify plastic model loads**: Check that "Loading custom trained model from: ..." appears
4. **Then try the full system**: `python improved_detection.py`

## 💡 IF ALL ELSE FAILS

You can still test the detection logic using the provided test images:

```bash
cd /c/Users/LOQ/Desktop/plastic-yolo
python test_image_detection.py
```

This will show you what detections are possible with your trained model on the sample images.

## 📞 WHEN TO SEEK FURTHER HELP

If you've tried:
- Multiple webcam indices
- Closed all other camera applications
- Verified webcam works in other software
- Still get "Failed to capture frame" or no detections

Then the issue may be specific to your webcam driver or Windows camera stack. In that case:
1. Try updating webcam drivers from manufacturer's website
2. Try a different webcam if available
3. Use the test images/video to validate the detection logic works