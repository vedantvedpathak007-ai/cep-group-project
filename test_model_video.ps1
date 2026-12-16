# Verify model file exists and can be loaded
$modelPath = "C:/Users/LOQ/Desktop/cep group project/runs/detect/plastic-yolo/runs/detect/train-enhanced/weights/best.pt"
$videoPath = "C:/Users/LOQ/Desktop/cep group project/plastic-yolo/test_output.mp4"

Write-Host "=== Model Verification ==="
if (Test-Path $modelPath) {
    Write-Host "✅ Model file exists"
    # Try to get file size
    $size = (Get-Item $modelPath).Length
    Write-Host "📁 Model file size: $size bytes"

    # Try to load with Python (if ultralytics is available)
    python -c "from ultralytics import YOLO; model = YOLO('$modelPath'); print('✅ Model loaded successfully'); print('Model names:', model.names)" 2>&1
} else {
    Write-Host "❌ Model file not found"
}

Write-Host "`n=== Video Verification ==="
if (Test-Path $videoPath) {
    Write-Host "✅ Video file exists"
    # Try to open video with OpenCV
    python -c "import cv2; cap = cv2.VideoCapture('$videoPath'); if cap.isOpened():
        print('✅ Video source accessible');
        ret, frame = cap.read();
        if ret:
            print('✅ Frame captured successfully');
        else:
            print('❌ Could not read frame');
        cap.release();
    else:
        print('❌ Video source not accessible')" 2>&1
} else {
    Write-Host "❌ Video file not found"
}

Write-Host "`n=== All checks completed ==="