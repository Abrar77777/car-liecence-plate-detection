import cv2
import os
from ultralytics import YOLO


class LicensePlateDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_and_crop(self, image_path, output_folder):
        image = cv2.imread(image_path)
        results = self.model(image)

        plate_count = 0
        h, w, _ = image.shape

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2 = map(int, box)

                # Add padding
                pad = 20
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)

                crop = image[y1:y2, x1:x2]

                # Skip very small crops
                if crop.shape[0] < 20 or crop.shape[1] < 50:
                    continue

                crop_filename = os.path.join(
                    output_folder, f"plate_{plate_count}.jpg"
                )
                cv2.imwrite(crop_filename, crop)

                plate_count += 1

        print(f"{plate_count} license plates detected.")
        return plate_count
