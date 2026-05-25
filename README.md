# Project Overview

## 1. Introduction

- **What the project does**: A local, realtime face recognition attendance web app built with Streamlit. The system uses your webcam to detect faces, extract embeddings, match against stored identities, and log attendance in SQLite.
- **Main features**:
  - Realtime webcam recognition with bounding boxes, names, and similarity score.
  - Student registration with a face preview capture.
  - Attendance logging and a lightweight dashboard.
  - Local-only inference and local SQLite storage.

## 2. Tech Stack

- **Python**: 3.8+
- **UI**: Streamlit + streamlit-webrtc
- **AI / CV**: OpenCV (YuNet + SFace), NumPy, Pillow
- **Database**: SQLite (built-in `sqlite3`)
- **Models**: ONNX in `weights/` (YuNet detection, SFace recognition)

## 3. Architecture

Webcam → Streamlit UI → streamlit-webrtc → FaceEngine → SQLite

All inference runs locally inside a single Streamlit process. No external backend.

## 4. Project structure

```
.
├─ App.py
├─ face_engine.py
├─ database.py
├─ ui/
│  ├─ dashboard.py
│  ├─ register.py
│  └─ attendance.py
├─ weights/
│  ├─ face_detection_yunet_2023mar.onnx
│  └─ face_recognition_sface_2021dec.onnx
├─ assets/
└─ face_system.db
```

- `App.py`: Streamlit entrypoint with tabs, sidebar, and webrtc pipeline.
- `face_engine.py`: Loads YuNet + SFace and provides detection, embedding, and matching.
- `database.py`: SQLite schema, student CRUD, and attendance logging.
- `ui/`: Dashboard, registration, and attendance views.

## 5. Face recognition pipeline

Frame → Detect → Align/Crop → Embed → Compare → Render Result

- **Detection**: YuNet ONNX model (`face_detection_yunet_2023mar.onnx`).
- **Embedding**: SFace ONNX model (`face_recognition_sface_2021dec.onnx`).
- **Comparison**: Cosine similarity via `cv2.FaceRecognizerSF_FR_COSINE`.
- **Threshold**: Default 0.5, adjustable from the Streamlit sidebar.

## 6. Database design

- **students**: `student_id` (PK), `name`, `feature` (float32 BLOB), `created_at`
- **attendance**: `id`, `student_id`, `location`, `timestamp`, `score`

Embeddings are stored as raw float32 bytes and loaded into memory on startup for fast 1:N matching.

## 7. How to run

1. Put the ONNX models in `weights/`.
2. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run App.py
```

## 8. UI guide

- **Live**: realtime webcam stream with bounding boxes and similarity score.
- **Register**: capture a face from the latest frame, input student ID + name, and save.
- **Attendance**: one-click check-in for the last recognized face (fixed location field).
- **Dashboard**: total students, attendance today, and latest logs.

## 9. Performance notes

- Designed for local use on a normal laptop.
- Expected realtime performance around 10–20 FPS depending on hardware.
- Best for small-to-medium class sizes using in-memory embedding matching.
