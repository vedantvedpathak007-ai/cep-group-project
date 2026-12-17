import cv2
import argparse
import time

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='0')
    return parser.parse_args()

args = parse_args()
print(f"Source: {args.source}")

if args.source.isdigit():
    cap = cv2.VideoCapture(int(args.source))
else:
    cap = cv2.VideoCapture(args.source)

print("Opened:", cap.isOpened())
if cap.isOpened():
    ret, frame = cap.read()
    print("Read frame:", ret)
    if ret:
        print("Frame shape:", frame.shape)
    cap.release()
else:
    print("Failed to open video source")