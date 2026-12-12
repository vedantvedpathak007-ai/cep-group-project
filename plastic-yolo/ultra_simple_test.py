#!/usr/bin/env python3
"""
Ultra-simple test: Draw a grid on the center of the frame if webcam works
This is to verify the drawing mechanism itself works
"""

import cv2
import numpy as np

def draw_test_grid(frame):
    """Draw a simple test grid in the center of the frame"""
    h, w = frame.shape[:2]

    # Define a box in the center
    box_width, box_height = 200, 200
    x1 = w//2 - box_width//2
    y1 = h//2 - box_height//2
    x2 = x1 + box_width
    y2 = y1 + box_height

    # Make sure it's within bounds
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return frame

    # Create overlay
    overlay = frame.copy()

    # Grid settings
    GRID_COLOR = (0, 255, 255)      # Cyan
    GRID_THICKNESS = 2
    GRID_SPACING = 20

    # Draw grid lines
    # Vertical lines
    for x in range(x1 + GRID_SPACING, x2, GRID_SPACING):
        cv2.line(overlay, (x, y1), (x, y2), GRID_COLOR, GRID_THICKNESS)

    # Horizontal lines
    for y in range(y1 + GRID_SPACING, y2, GRID_SPACING):
        cv2.line(overlay, (x1, y), (x2, y), GRID_COLOR, GRID_THICKNESS)

    # Apply overlay
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    # Draw border
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return frame

def main():
    print("Testing webcam and grid drawing...")

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Webcam opened successfully")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Draw test grid
        frame_with_grid = draw_test_grid(frame.copy())

        # Add text
        cv2.putText(frame_with_grid, "TEST GRID - Webcam Working", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('Webcam Test - Press q to quit', frame_with_grid)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test completed.")

if __name__ == "__main__":
    main()