# 🚦 Helmetless Bikers Detection and Number Plate Recognition System

An AI-powered traffic monitoring system that detects motorcycle riders, identifies helmet violations, and recognizes vehicle number plates using YOLOv3, OpenCV, and Optical Character Recognition (OCR).

## 🌐 Project Links

- **Live Demo:** [Try the Application](https://helmetless-bikers-detection-and-number-plate-recognition.streamlit.app/)
- **GitHub Repository:** [View Source Code](https://github.com/GajwariSravanthi/Helmetless-Bikers-Detection-and-Number-plate-Recognition)
- **Hugging Face:** [Pre-trained Model Weights](https://huggingface.co/Gajwarisravanthi11/helmet-detection-weights)

---

## 📌 Project Overview

Road safety is a major concern, and wearing a helmet is essential for motorcycle riders.

This project aims to automate helmet violation detection using computer vision and deep learning techniques.

The system uses YOLOv3 object detection models to identify motorcycles, riders, and helmet-related objects. When a potential helmet violation is detected, the application uses Optical Character Recognition (OCR) to extract the vehicle registration number from its number plate.

An interactive web application is developed using Streamlit, allowing users to upload images and videos and view the detection results.

## ✨ Key Features

- **Motorcycle and Rider Detection:** Identifies motorcycles and riders from input images and videos.
- **Helmet Detection:** Detects helmet-related objects using a custom-trained YOLOv3 model.
- **Helmet Violation Identification:** Identifies potential cases of riders travelling without helmets.
- **Number Plate Recognition:** Extracts vehicle registration text using OCR.
- **Image Analysis:** Supports image uploads for automated detection.
- **Video Analysis:** Processes video input for object detection.
- **Interactive Web Interface:** Provides an easy-to-use Streamlit application.
- **Cloud Deployment:** Accessible through a publicly hosted web application.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv3 | Object detection |
| OpenCV | Image and video processing |
| NumPy | Numerical computations |
| RapidOCR | Number plate text recognition |
| Streamlit | Web application development |
| Pillow | Image handling |
| Hugging Face | Hosting trained model weights |

## 🧠 Models Used

The project uses two YOLOv3 models:

**1. YOLOv3 Object Detection Model**
- Detects people and motorcycles.
- Identifies relevant objects in images and video frames.

**2. Custom-Trained YOLOv3 Helmet Detection Model**
- Detects helmet-related objects.
- Helps identify potential helmet violations.

The trained model weights are hosted on Hugging Face and downloaded by the application when required.

## ⚙️ System Workflow

1. The user uploads an image or video through the Streamlit interface.
2. OpenCV reads and processes the input.
3. The first YOLOv3 model detects people and motorcycles.
4. The custom-trained YOLOv3 model detects helmet-related objects.
5. The system identifies potential helmet violations using detection results.
6. The relevant number plate region is processed using OCR.
7. The recognized registration text and detection results are displayed in the application.

## 📂 Project Structure

```text
Helmetless-Bikers-Detection-and-Number-Plate-Recognition/
│
├── app.py
├── detector.py
├── requirements.txt
├── packages.txt
│
├── yolov3model/
│   ├── yolov3.cfg
│   └── yolov3-labels
│
├── Models/
│   ├── yolov3-obj.cfg
│   └── obj.names
│
├── .streamlit/
│   └── secrets.toml
│
└── README.md
```

*Note: This represents the main project structure. Update it if your repository contains additional files or directories.*

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/GajwariSravanthi/Helmetless-Bikers-Detection-and-Number-plate-Recognition.git
```

### 2. Navigate to the project directory

```bash
cd Helmetless-Bikers-Detection-and-Number-plate-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Model Weights

The YOLOv3 model weights are hosted on Hugging Face and downloaded automatically by the application when required.

Configure the following variables in Streamlit Cloud under **App Settings → Secrets**:

```toml
YOLO_WEIGHTS_URL = "your_yolov3_weights_url"
HELMET_WEIGHTS_URL = "your_helmet_weights_url"
```

For local execution, configure the same variables in `.streamlit/secrets.toml`.

**Important:** Do not upload `secrets.toml` to GitHub. Keep configuration values outside your source code.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

The trained YOLOv3 model weights are hosted separately on Hugging Face to avoid storing large model files directly in the GitHub repository.

**Live Application:**  
https://helmetless-bikers-detection-and-number-plate-recognition.streamlit.app/

## 🎯 Applications

- Automated traffic monitoring.
- Helmet violation identification.
- Road safety monitoring systems.
- Vehicle number plate recognition.
- Intelligent transportation systems.

## 🔮 Future Enhancements

- Integrate real-time CCTV camera monitoring.
- Improve detection accuracy under different lighting and weather conditions.
- Store detected violations in a database.
- Generate automated traffic violation reports.
- Improve OCR accuracy for different vehicle registration formats.
- Add timestamp and location information to detected violations.

## 👩‍💻 Author

**Gajwari Sravanthi**

Final-Year Computer Science and Engineering Student  
Specialization: Artificial Intelligence and Machine Learning

- **GitHub:** [GajwariSravanthi](https://github.com/GajwariSravanthi)
- **LinkedIn:** [Gajwari Sravanthi](https://www.linkedin.com/in/gajwari-sravanthi-10130134b/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python | Computer Vision | Deep Learning | Streamlit**
