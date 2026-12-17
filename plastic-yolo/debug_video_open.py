import cv2
import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='0')
    return parser.parse_args()

args = parse_args()
print(f"Source: {args.source}")

try:
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)

    print("Opened:", cap.isOpened())
    if not cap.isOpened():
        print("Error: Could not open video source")
        # Let's see what cv2 says about the error
        print("Video properties:")
        print(f"  Frame width: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
        print(f"  Frame height: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
        print(f"  FPS: {cap.get(cv2.CAP_PROP_FPS)}")
    else:
        ret, frame = cap.read()
        print("Read frame:", ret)
        if ret:
            print("Frame shape:", frame.shape)
        cap.release()
except Exception as e:
    print(f"Exception: {e}")
    sys.exit(1)