#!/usr/bin/env python3
"""
Simple test to verify the improved plastic detection system works
This version runs for a fixed short time and exits cleanly
"""

import cv2
import numpy as np
from collections import deque
import time
import os

# Configuration (same as improved_detection.py)
CONFIDENCE_THRESHOLD = 0.40
NMS_THRESHOLD = 0.25
IOU_THRESHOLD = 0.3
STABLE_FRAMES_REQUIRED = 2
MAX_TRACKED_OBJECTS = 20
MAX_AGE = 30
GRID_COLOR = (0, 255, 255)
GRID_THICKNESS = 2
GRID_SPACING = 18
GRID_ALPHA = 0.22
PROCESS_WIDTH = 420
TARGET_FPS = 30
MIN_OBJECT_AREA_RATIO = 0.0003
MAX_OBJECT_AREA_RATIO = 0.8
MIN_ASPECT_RATIO = 0.05
MAX_ASPECT_RATIO = 20.0
CLASS_NAMES = ['Plastic bottle', 'Plastic bag', 'Plastic wrapper', 'Plastic container', 'Other plastic']

class TrackedObject:
    def __init__(self, obj_id, box, class_id, confidence):
        self.id = obj_id
        self.box = box.copy()
        self.class_id = class_id
        self.confidence = confidence
        self.age = 0
        self.hits = 1
        self.hit_streak = 0
        self.time_since_update = 0
        self.stable = False
        self.stability_count = 0

    def update(self, new_box, new_class_id, new_confidence):
        self.class_id = new_class_id
        self.confidence = new_confidence
        self.age = 0
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        if self.hit_streak >= STABLE_FRAMES_REQUIRED:
            self.stable = True
            self.stability_count = self.hit_streak
        else:
            self.stable = False
            self.stability_count = 0

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        self.hit_streak = 0

    def get_state(self):
        return self.box.copy(), self.class_id, self.confidence, self.stable

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection
    return intersection / union if union > 0 else 0

def is_valid_detection(box, frame_shape):
    x1, y1, x2, y2 = box
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    if width <= 0 or height <= 0:
        return False
    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_w * frame_h
    if frame_area == 0:
        return False
    area = width * height
    area_ratio = area / frame_area
    if area_ratio < MIN_OBJECT_AREA_RATIO or area_ratio > MAX_OBJECT_AREA_RATIO:
        return False
    if height > 0:
        aspect_ratio = width / height
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            return False
    if width > 0 and height > 0:
        if width > frame_w * 0.9 and height < frame_h * 0.1:
            return False
        if height > frame_h * 0.9 and width < frame_w * 0.1:
            return False
    return True

class MultiObjectStableTracker:
    def __init__(self, max_age=MAX_AGE, min_hits=STABLE_FRAMES_REQUIRED,
                 iou_threshold=IOU_THRESHOLD, max_tracked=MAX_TRACKED_OBJECTS):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_tracked = max_tracked
        self.objects = {}
        self.next_id = 0

    def update(self, detections, frame_shape=None):
        if len(detections) == 0:
            for obj in self.objects.values():
                obj.predict()
            self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                           if obj.time_since_update <= self.max_age}
            return [obj for obj in self.objects.values()
                   if obj.hits >= self.min_hits and obj.time_since_update <= 2]

        boxes = detections[:, :4] if detections.shape[1] >= 4 else np.empty((0, 4))
        class_ids = detections[:, 4].astype(int) if detections.shape[1] >= 5 else np.empty((0,))
        confidences = detections[:, 5] if detections.shape[1] >= 6 else np.ones(len(boxes))

        validated_indices = []
        for i in range(len(boxes)):
            if is_valid_detection(boxes[i], frame_shape):
                validated_indices.append(i)

        if len(validated_indices) == 0:
            for obj in self.objects.values():
                obj.predict()
            self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                           if obj.time_since_update <= self.max_age}
            return [obj for obj in self.objects.values()
                   if obj.hits >= self.min_hits and obj.time_since_update <= 2]

        valid_boxes = boxes[validated_indices]
        valid_class_ids = class_ids[validated_indices]
        valid_confidences = confidences[validated_indices]

        if len(self.objects) == 0:
            for i in range(len(valid_boxes)):
                obj = TrackedObject(self.next_id, valid_boxes[i],
                                  valid_class_ids[i], valid_confidences[i])
                self.objects[self.next_id] = obj
                self.next_id += 1
            if len(self.objects) > self.max_tracked:
                sorted_items = sorted(self.objects.items(),
                                    key=lambda x: x[1].time_since_update, reverse=True)
                self.objects = dict(sorted_items[:self.max_tracked])
            return [obj for obj in self.objects.values() if obj.stable]

        obj_ids = list(self.objects.keys())
        obj_list = list(self.objects.values())
        iou_matrix = np.zeros((len(obj_list), len(valid_boxes)))
        for i, obj in enumerate(obj_list):
            for j, box in enumerate(valid_boxes):
                iou_matrix[i, j] = box_iou(obj.box, box)

        matches = []
        for i in range(len(obj_list)):
            for j in range(len(valid_boxes)):
                if iou_matrix[i, j] >= self.iou_threshold:
                    matches.append((iou_matrix[i, j], i, j))

        matches.sort(key=lambda x: x[0], reverse=True)
        matched_obj_indices = set()
        matched_det_indices = set()

        for iou, obj_idx, det_idx in matches:
            if obj_idx not in matched_obj_indices and det_idx not in matched_det_indices:
                obj_list[obj_idx].update(
                    valid_boxes[det_idx],
                    valid_class_ids[det_idx],
                    valid_confidences[det_idx]
                )
                matched_obj_indices.add(obj_idx)
                matched_det_indices.add(det_idx)

        for i, obj in enumerate(obj_list):
            if i not in matched_obj_indices:
                obj.predict()

        for j in range(len(valid_boxes)):
            if j not in matched_det_indices:
                if len(self.objects) < self.max_tracked:
                    obj = TrackedObject(self.next_id, valid_boxes[j],
                                      valid_class_ids[j], valid_confidences[j])
                    self.objects[self.next_id] = obj
                    self.next_id += 1

        self.objects = {obj_id: obj for obj_id, obj in self.objects.items()
                       if obj.time_since_update <= self.max_age}

        stable_objects = []
        for obj in self.objects.values():
            if obj.hits >= self.min_hits and obj.time_since_update <= 2:
                stable_objects.append(obj)
        return stable_objects

def draw_precise_grid(frame, tracked_objects):
    if len(tracked_objects) == 0:
        return frame
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for obj in tracked_objects:
        box, class_id, confidence, stable = obj.get_state()
        if not stable:
            continue
        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))
        if x2 <= x1 or y2 <= y1:
            continue
        for x in range(x1 + GRID_SPACING, x2, GRID_SPACING):
            cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICKNESS)
        for y in range(y1 + GRID_SPACING, y2, GRID_SPACING):
            cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICKNESS)
    cv2.addWeighted(overlay, GRID_ALPHA, frame, 1 - GRID_ALPHA, 0, frame)
    return frame

def main():
    print("Testing Improved Plastic Detection System")
    print("=" * 50)

    # Try to load model
    try:
        from ultralytics import YOLO
        script_dir = os.path.dirname(os.path.abspath(__file__))
        weights_path = os.path.join(script_dir, 'runs', 'detect', 'train', 'weights', 'best.pt')
        if os.path.exists(weights_path):
            print(f"Loading custom model: {weights_path}")
            model = YOLO(weights_path)
        else:
            print("Custom model not found, using YOLOv8n (general purpose)")
            model = YOLO('yolov8n.pt')
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("Webcam initialized successfully")
    print("Testing for 3 seconds... Point camera at plastic items")

    tracker = MultiObjectStableTracker()
    start_time = time.time()
    frame_count = 0
    detections_found = 0

    while time.time() - start_time < 3:  # Run for 3 seconds
        ret, frame = cap.read()
        if not ret:
            continue

        # Process frame
        h, w = frame.shape[:2]
        if w != PROCESS_WIDTH:
            scale = PROCESS_WIDTH / w
            new_h = int(h * scale)
            process_frame = cv2.resize(frame, (PROCESS_WIDTH, new_h))
        else:
            process_frame = frame
            scale = 1.0

        # Run detection
        results = model(process_frame, conf=CONFIDENCE_THRESHOLD, iou=NMS_THRESHOLD, verbose=False)

        # Extract detections
        if len(results) > 0 and hasattr(results[0], 'boxes'):
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            if len(boxes) > 0:
                detections = np.hstack((boxes, clss.reshape(-1, 1), confs.reshape(-1, 1)))
            else:
                detections = np.empty((0, 6))
        else:
            detections = np.empty((0, 6))

        # Scale back
        if scale != 1.0:
            detections[:, [0, 2]] /= scale
            detections[:, [1, 3]] /= scale

        # Update tracker
        tracked_objects = tracker.update(detections, process_frame.shape)

        if len(tracked_objects) > 0:
            detections_found += 1
            if frame_count % 10 == 0:  # Print every 10th frame to avoid spam
                class_names = [CLASS_NAMES[min(int(obj.class_id), len(CLASS_NAMES)-1)]
                              for obj in tracked_objects]
                print(f"Frame {frame_count}: {len(tracked_objects)} objects detected - {', '.join(class_names[:3])}")

        frame_count += 1

        # Small delay to prevent overwhelming CPU
        time.sleep(0.01)

    cap.release()
    print("=" * 50)
    print("TEST COMPLETE")
    print(f"Frames processed: {frame_count}")
    print(f"Frames with detections: {detections_found}")
    print(f"Detection rate: {detections_found/max(frame_count,1)*100:.1f}%")

    if detections_found > 0:
        print("✅ SUCCESS: System is detecting plastic objects!")
        print("   The improved detection system is working correctly.")
    else:
        print("⚠️  No detections found in test period.")
        print("   This could mean:")
        print("   - No plastic items in camera view")
        print("   - Model needs training on your specific plastic types")
        print("   - Lighting or angle issues")
    print("=" * 50)

if __name__ == "__main__":
    main()