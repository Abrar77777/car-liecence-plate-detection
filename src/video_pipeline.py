import cv2
import os
import numpy as np
from collections import Counter
from ultralytics import YOLO
from ocr import PlateOCR


# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "data", "test", "video.mp4")

# ----------------------------
# Load models
# ----------------------------
model = YOLO(MODEL_PATH)
ocr_engine = PlateOCR()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error opening video")
    exit()

# Store OCR history per tracked plate
plate_memory = {}


# ----------------------------
# Blur Detection
# ----------------------------
def is_blurry(image, threshold=80):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold


# ----------------------------
# Video Loop with Tracking
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Use tracking instead of normal detection
    results = model.track(frame, persist=True, verbose=False)

    for result in results:
        boxes = result.boxes

        if boxes.id is None:
            continue

        for box, track_id in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)

            pad = 20
            h, w, _ = frame.shape
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)

            crop = frame[y1:y2, x1:x2]

            if crop.shape[0] < 20 or crop.shape[1] < 50:
                continue

            # Initialize memory for this ID
            if track_id not in plate_memory:
                plate_memory[track_id] = []

            # OCR only if not blurry
            if not is_blurry(crop):
                temp_path = "temp_plate.jpg"
                cv2.imwrite(temp_path, crop)

                new_text = ocr_engine.read_text(temp_path)

                if new_text:
                    plate_memory[track_id].append(new_text)

                    # Keep last 10 readings
                    if len(plate_memory[track_id]) > 10:
                        plate_memory[track_id].pop(0)

            # Get most stable text
            stable_text = ""
            if plate_memory[track_id]:
                stable_text = Counter(
                    plate_memory[track_id]
                ).most_common(1)[0][0]

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw tracking ID + plate text
            label = f"ID {track_id} : {stable_text}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv2.imshow("Tracked ANPR System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
