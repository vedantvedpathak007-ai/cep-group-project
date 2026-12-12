# 🚀 Plastic Waste Detection - Usage Guide

## 📁 Files Created
- `realtime_detection_enhanced.py` - Enhanced detection script with multiple input/output options
- `USAGE_GUIDE.md` - This guide
- Sample test outputs: `test_output.mp4` and detection `.txt` files

## 🎯 Enhanced Script Features

The enhanced script supports:
- **Multiple Input Sources:**
  - Webcam (`--source 0` or `--source 1` for different cameras)
  - Video files (`--source path/to/video.mp4`)
  - Image folders (`--source path/to/folder/`)
- **Output Options:**
  - Save annotated video (`--output path/to/output.mp4`)
  - Save detection results as text files (`--save-txt`)
  - Real-time display (`--show`)
- **Configuration:**
  - Adjustable confidence threshold (`--conf 0.25`)
  - Flexible processing modes

## 📋 Usage Examples

### 1. Webcam Real-Time Detection
```bash
python realtime_detection_enhanced.py --source 0 --show
```
- Uses default webcam (index 0)
- Shows live detection window
- Press 'q' to quit

### 2. Process Video File
```bash
python realtime_detection_enhanced.py --source my_video.mp4 --output result.mp4 --show
```
- Processes `my_video.mp4`
- Saves annotated output to `result.mp4`
- Shows processing in real-time window

### 3. Process Image Folder (Batch Processing)
```bash
python realtime_detection_enhanced.py --source ./test_images/ --output detections.mp4 --save-txt
```
- Processes all images in `./test_images/`
- Creates video detections.mp4
- Saves individual detection results as .txt files
- No display (faster for batch processing)

### 4. High-Confidence Detection Only
```bash
python realtime_detection_enhanced.py --source 0 --conf 0.5 --show
```
- Only shows detections with ≥50% confidence
- Reduces false positives

### 5. Save Text Results Only (No Video)
```bash
python realtime_detection_enhanced.py --source ./images/ --save-txt
```
- Processes images
- Saves detection coordinates to .txt files (YOLO format)
- No video output or display

## 📊 Output Formats

### Detection Text Files (when using `--save-txt`)
Each line format: `class_id x_center y_center width height confidence`
- Values are normalized (0-1 range)
- Class IDs match your training:
  - 0: Plastic bottle
  - 1: Plastic bag
  - 2: Plastic wrapper
  - 3: Plastic container
  - 4: Other plastic

Example line: `0 0.523 0.481 0.124 0.235 0.876`

### Performance Metrics
When using `--show`, you'll see:
- **FPS:** Frames per second (higher = faster)
- **Speed breakdown:** Preprocess, Inference, Postprocess times
- **Detection counts:** Per class in current frame

## 🖥️ Hardware Requirements

### Minimum Requirements:
- **CPU:** Modern processor (your 13th Gen Intel Core i7-13650HX is excellent)
- **RAM:** 8GB+ recommended
- **Storage:** SSD for faster loading (model is 11.7 MB ONNX)
- **OS:** Windows 10/11 (tested on your system)

### Expected Performance (on your hardware):
- **ONNX CPU Execution:** ~30-50ms per image (~20-30 FPS)
- **First frame slower** due to model loading and initialization
- **Subsequent frames** much faster as shown in our test (7-40ms range)

## 🧪 Testing Your Setup

### Quick Test with Provided Samples:
```bash
# Test with the sample images we prepared
python realtime_detection_enhanced.py --source test_video_input --output test_result.mp4 --show --save-txt
```

### Test with Your Own Videos:
1. Place your video in the plastic-yolo folder
2. Run: `python realtime_detection_enhanced.py --source your_video.mp4 --output result.mp4 --show`

### Test with Image Collection:
1. Put test images in a folder (e.g., `my_test_images/`)
2. Run: `python realtime_detection_enhanced.py --source my_test_images/ --output results.mp4 --save-txt`

## 🔧 Troubleshooting

### Common Issues:
1. **"Could not open webcam"**
   - Try different source numbers: `--source 1`, `--source 2`
   - Ensure no other app is using the webcam
   - Check webcam permissions in Windows Settings

2. **Model loading errors**
   - Ensure you're running from the plastic-yolo directory
   - Verify `runs/detect/train-8/weights/best.onnx` exists
   - The model file should be ~11.7 MB

3. **Slow performance**
   - First few frames are always slower (model initialization)
   - Close other applications to free CPU resources
   - The ONNX model is already optimized for CPU inference

4. **No detections showing**
   - Lower confidence threshold: `--conf 0.1`
   - Ensure adequate lighting and visibility
   - Verify objects match trained classes (plastic bottles, bags, etc.)

## 📈 Next Steps for Deployment

### For Raspberry Pi Edge Deployment:
1. **Transfer the ONNX model:** `best.onnx` (11.7 MB)
2. **Install dependencies on Pi:**
   ```bash
   pip install opencv-python ultralytics numpy
   ```
3. **Run similar command:**
   ```bash
   python realtime_detection_enhanced.py --source 0 --output pi_output.mp4 --show
   ```

### For Integration into Applications:
- The detection logic is in the `results = model(frame, conf=args.conf)` line
- Access raw results via `results[0].boxes` for custom processing
- Text file output provides standardized detection format

## 📝 Notes

- The script uses your trained model with **74.9% mAP50** validation score
- Particularly strong on plastic container class (99.5% mAP50)
- Good general performance across all plastic types
- Ready for real-world deployment in waste management systems

**Happy detecting!** Let me know if you need help with specific use cases or integration.
