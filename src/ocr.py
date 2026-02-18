import easyocr
import cv2
import re


class PlateOCR:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False)

    def preprocess(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return gray

    def clean_text(self, text):
        text = text.upper()
        return re.sub(r'[^A-Z0-9]', '', text)

    def enforce_plate_pattern(self, text):
        if len(text) < 8:
            return text

        text = list(text)

        for i in range(3):
            if text[i].isdigit():
                text[i] = self.digit_to_letter(text[i])

        for i in range(3, 7):
            if text[i].isalpha():
                text[i] = self.letter_to_digit(text[i])

        if text[7].isdigit():
            text[7] = self.digit_to_letter(text[7])

        return "".join(text)

    def letter_to_digit(self, char):
        mapping = {
            "O": "0",
            "I": "1",
            "L": "4",
            "Z": "2",
            "S": "5",
            "B": "8"
        }
        return mapping.get(char, char)

    def digit_to_letter(self, char):
        mapping = {
            "0": "O",
            "1": "I",
            "2": "Z",
            "5": "S",
            "8": "B"
        }
        return mapping.get(char, char)

    def read_text(self, image_path):
        image = cv2.imread(image_path)
        processed = self.preprocess(image)

        results = self.reader.readtext(processed)

        extracted_text = ""

        for (bbox, text, confidence) in results:
            if confidence > 0.4:
                extracted_text += text

        cleaned = self.clean_text(extracted_text)
        final_text = self.enforce_plate_pattern(cleaned)

        return final_text
