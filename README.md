# Helmetless Biker Detection & Number Plate Recognition (Streamlit)

Web-ready Streamlit version of the Helmet Detection & ANPR system using **YOLOv3 (OpenCV DNN)** and **License Plate OCR (`rapidocr-onnxruntime`)**.

## Project Structure

```text
HelmetDetection_Streamlit/
├── app.py                   # Streamlit web interface
├── detector.py              # YOLOv3 + OpenCV DNN + plate localization & OCR pipeline
├── yoloDetection.py         # COCO YOLOv3 motorbike/person bounding-box helpers
├── requirements.txt         # Cloud-ready dependencies (opencv-python-headless)
├── .streamlit/
│   └── config.toml          # Streamlit headless server configuration
├── .gitignore
├── Models/                  # Copy from HelmetDetection/Models/ (yolov3-obj.cfg, obj.names, yolov3-obj_2400.weights)
├── yolov3model/             # Copy from HelmetDetection/yolov3model/ (yolov3.cfg, yolov3-labels, yolov3.weights)
└── bikes/                   # Optional sample test images
```

## Run Locally

1. Copy `Models/`, `yolov3model/`, and optionally `bikes/` into `HelmetDetection_Streamlit/`.
2. Install dependencies:
   ```bat
   pip install -r requirements.txt
   ```
3. Start the Streamlit app:
   ```bat
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

Because GitHub has a **100 MB** file limit and the two `.weights` files are ~246 MB and ~248 MB:
1. Push this repository (without `*.weights`, already listed in `.gitignore`) to GitHub.
2. Upload `yolov3.weights` and `yolov3-obj_2400.weights` to Hugging Face or a GitHub Release.
3. In **Streamlit Community Cloud → App Settings → Secrets**, add:
   ```toml
   YOLO_WEIGHTS_URL = "https://your-direct-download-url/yolov3.weights"
   HELMET_WEIGHTS_URL = "https://your-direct-download-url/yolov3-obj_2400.weights"
   ```
4. Set the main file path to `app.py` and deploy.
