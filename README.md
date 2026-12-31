# Real-Time Face Recognition (OpenCV SFace + Docker Qdrant)

A lightweight, real-time webcam face registration and recognition system built with Python, OpenCV (`YuNet` + `SFace`), and Qdrant vector database running in Docker.

## Project Structure
- `phase1_cam_test.py` — Verifies webcam access via OpenCV.
- `phase2_detect.py` — Detects faces using YuNet and prints 128-D SFace embeddings.
- `phase3_qdrant.py` — Captures a face from the webcam and stores its 128-D vector in Qdrant.
- `phase4_qdrant.py` — Performs live camera recognition against stored Qdrant vectors.

## Setup Instructions

### 1. Install Python Dependencies
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download OpenCV ONNX Models
Download both models from [OpenCV Zoo](https://github.com) into the root project folder:
- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

### 3. Start Qdrant Vector Database (Docker)
```cmd
docker run -d --name qdrant-face -p 6333:6333 -v "%cd%\qdrant_storage:/qdrant/storage" qdrant/qdrant
```

### 4. Run Registration & Recognition
```cmd
python phase3_qdrant.py
python phase4_qdrant.py
```
