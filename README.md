<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv11-FF6F00?style=for-the-badge&logo=yolo&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</div>

<h1 align="center">🚂 Railway Track Obstacle Detection System</h1>

<p align="center">
  <b>A highly optimized, computer vision pipeline designed to prevent railway accidents by detecting fallen trees, vehicles, animals, and other obstacles on tracks in real-time.</b>
</p>


---

## 📸 System Inference

<img width="1536" height="846" alt="image" src="https://github.com/user-attachments/assets/61f5576d-03de-4505-a999-548d3b56c5ae" />

<img width="1423" height="888" alt="image" src="https://github.com/user-attachments/assets/d7784b40-4b79-40a7-b915-4e4ea99b49d5" />

<img width="1437" height="887" alt="image" src="https://github.com/user-attachments/assets/5fa68646-8215-4134-9292-0ca0ce800455" />





---

## 🚀 The Problem

Trains operate at high speeds and require immensely long stopping distances. If an obstacle—such as a fallen tree, a stalled vehicle, or wandering livestock—blocks the track, the train engineer needs to be alerted **immediately** to engage emergency brakes. 

Traditional object detection systems analyze the entire frame, leading to constant "false alarms" from objects safely off to the side of the tracks (like trees in a forest or cars on an adjacent road).

## 💡 The Solution

This system introduces a robust **Geometry & AI-Aware Pipeline** that specifically isolates the railway tracks (Region of Interest) and cross-references dual AI models to accurately classify obstacles as either `DANGER` (on the tracks) or `SAFE` (off the tracks). 

It intelligently ignores background noise and only triggers safety alerts when an object's bounding box directly overlaps with the rail lines.

---

## 🏗️ Architecture & Pipeline Workflow

The pipeline is entirely modular and split into 5 core architectural components:

1. **Dual YOLO Detection (`yolo_detector.py`)**
   - Runs two YOLOv11 models concurrently. 
   - **Model 1**: A custom-trained YOLOv11s model specifically optimized to detect **Fallen Trees**.
   - **Model 2**: The official COCO YOLOv11s model configured to detect standard obstacles (Vehicles, Animals, etc.).
2. **Cross-Model NMS (`detection_merger.py`)**
   - Applies greedy Intersection-over-Union (IoU) deduplication to smoothly merge bounding boxes from both models, preventing overlapping detections.
3. **Track ROI Generation (`track_detector.py`)**
   - Dynamically calculates a highly precise trapezoidal Region of Interest (ROI) mask that perfectly traces the steel rail lines, ignoring trackside foliage.
4. **Proximity Alert Logic (`roi_analyzer.py`)**
   - Performs a highly efficient **Mask-Based Overlap Calculation**. If even a single pixel of an obstacle's bounding box intersects with the green track ROI mask, it instantly triggers a `🚨 DANGER` alert.
5. **HUD Visualizer (`visualizer.py`)**
   - A professional Heads-Up Display rendering color-coded bounding boxes, FPS counters, and dynamic flashing warning banners.

---

## 📥 Download Custom Model

The custom-trained YOLOv11s model for detecting **Fallen Trees** is available for download to use alongside the standard COCO model.

<a href="https://drive.google.com/file/d/1YHbc3T2hafmxtfXd7ApFgXOP3be-GpG-/view?usp=sharing" target="_blank">
  <img src="https://img.shields.io/badge/Download_Model-best.pt-blue?style=for-the-badge&logo=download" alt="Download Custom Model" />
</a>



---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Railway-Track-Obstacle-Detection.git
cd Railway-Track-Obstacle-Detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Inference Pipeline
Ensure your video and model paths are correctly set in `config.py`, then run:
```bash
python run_inference.py
```
The processed video will be saved as `output_track_obstacle_detection.mp4`.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
