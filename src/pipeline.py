import os
from detect import LicensePlateDetector
from ocr import PlateOCR

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
IMAGE_PATH = os.path.join(BASE_DIR, "data", "test", "car1.jpg")
CROP_FOLDER = os.path.join(BASE_DIR, "outputs", "cropped_plates")

os.makedirs(CROP_FOLDER, exist_ok=True)

# Initialize
detector = LicensePlateDetector(MODEL_PATH)
ocr_engine = PlateOCR()

# Detect plates
num_plates = detector.detect_and_crop(IMAGE_PATH, CROP_FOLDER)

# Run OCR on each cropped plate
if num_plates > 0:
    for i in range(num_plates):
        plate_path = os.path.join(CROP_FOLDER, f"plate_{i}.jpg")

        text = ocr_engine.read_text(plate_path)

        print(f"Plate {i} Text: {text}")
else:
    print("No plates detected.")
