# 🚗 Real-Time Automatic Number Plate Recognition (ANPR) System

A real-time Automatic Number Plate Recognition (ANPR) system built using:

- **YOLO** – License plate detection  
- **EasyOCR** – Text extraction  
- **ByteTrack (YOLO tracking)** – Multi-object tracking  
- **OpenCV** – Video processing  
- **Python** – Core implementation  

---

## 📌 Project Overview

This system detects license plates from video streams, extracts the plate number using OCR, and tracks multiple vehicles simultaneously.

It includes:

- Real-time video detection
- Multi-vehicle tracking with unique IDs
- OCR stabilization using majority voting
- Structural correction for license plate patterns
- Blur filtering for improved OCR accuracy

---

## 🧠 How It Works

```
Video Input
   ↓
YOLO Detection (License Plate)
   ↓
Tracking (ByteTrack)
   ↓
Crop Plate Region
   ↓
Preprocessing
   ↓
EasyOCR
   ↓
Structural Validation & Correction
   ↓
Stable Plate Display
```

---

## 📂 Project Structure

```
car-license-plate-detection/
│
├── src/
│   ├── detect.py
│   ├── ocr.py
│   ├── pipeline.py
│   └── video_pipeline.py
│
├── models/        # (Not included in repo)
├── data/          # (Not included in repo)
├── outputs/       # (Not included in repo)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Features

✔ Real-time license plate detection  
✔ Multi-vehicle tracking  
✔ Stable OCR across frames  
✔ Blur filtering  
✔ Pattern-based error correction  
✔ Clean modular architecture  

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/car-license-plate-detection.git
cd car-license-plate-detection
```

Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶ Run Video ANPR

Place your:

- Trained YOLO model inside `models/`
- Test video inside `data/test/`

Then run:

```bash
python src/video_pipeline.py
```

Press `Q` to exit.

---

## 📊 Example Use Cases

- Smart parking systems  
- Toll plaza automation  
- Entry/exit vehicle logging  
- Traffic monitoring  
- Law enforcement systems  

---

## 🔮 Future Improvements

- Database integration  
- Vehicle entry/exit counting  
- Web dashboard (Streamlit)  
- Cloud deployment  
- REST API integration  

---

## 📜 License

This project is for educational and research purposes.

---

## 👨‍💻 Author

Developed as a Computer Vision portfolio project demonstrating:

- Object Detection  
- OCR Integration  
- Tracking Systems  
- Real-time Video Processing  
- System Design  

