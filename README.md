# 👁️ VisionAI – Object Detection App

Real-time object detection using **YOLOv8** + **Flask** + interactive web UI.

---

## 🚀 Setup (Run Once)

### Step 1 — Open VS Code Terminal
```
Ctrl + ` (backtick)
```

### Step 2 — Create Virtual Environment
```bash
python -m venv venv
```

### Step 3 — Activate Virtual Environment
**Windows:**
```bash
venv\Scripts\activate
```
**Mac/Linux:**
```bash
source venv/bin/activate
```

### Step 4 — Install Dependencies
```bash
pip install -r requirements.txt
```
> ⏳ First install may take 2-3 minutes (downloads PyTorch + Ultralytics)

---

## ▶️ Run the App

```bash
python app.py
```

Open browser → **http://127.0.0.1:5000**

> 📥 On first run, YOLOv8 model (`yolov8n.pt`, ~6MB) downloads automatically.

---

## 🎯 How to Use

1. **Upload** any image (drag & drop or click)
2. Click **"Run Detection"**
3. See **annotated image** with bounding boxes
4. View detected **objects, categories & confidence scores**

---

## 📁 Project Structure

```
vision-detector/
│
├── app.py              ← Flask backend + YOLOv8 inference
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
│
└── static/
    ├── index.html      ← Frontend UI
    └── uploads/        ← Temp upload folder (auto-created)
```

---

## ⚙️ Tech Stack

| Component   | Technology         |
|-------------|-------------------|
| ML Model    | YOLOv8 Nano (COCO)|
| Backend     | Python + Flask    |
| Vision      | OpenCV + Pillow   |
| Frontend    | HTML + CSS + JS   |
| Classes     | 80 COCO classes   |

---

## 🎨 Detected Categories

- 👤 Person  🐾 Animal  🚗 Vehicle
- 🍽️ Food  📦 Object  💻 Electronics
- 👕 Clothing  🪑 Furniture  🌿 Nature

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| Port already in use | Change `port=5000` to `port=8080` in `app.py` |
| Slow first run | Model downloading — wait 30 seconds |
| No objects detected | Try image with clearer, well-lit subjects |
