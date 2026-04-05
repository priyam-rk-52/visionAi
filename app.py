"""
VisionAI - Object Detection App
Backend: Flask + YOLOv8 (Ultralytics)
Run: python app.py
"""

import os
import io
import base64
import json
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from PIL import Image
import cv2

# ── YOLOv8 load ──────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    print("✅ Ultralytics loaded")
    # Downloads yolov8n.pt automatically on first run (~6MB)
    model = YOLO("yolov8n.pt")
    print("✅ YOLOv8 Nano model ready")
except ImportError:
    print("❌ ultralytics not found. Run: pip install ultralytics")
    model = None

app = Flask(__name__, static_folder="static")
UPLOAD_FOLDER = Path("static/uploads")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# COCO class → category mapping
CATEGORY_MAP = {
    "person": "person", "bicycle": "vehicle", "car": "vehicle",
    "motorcycle": "vehicle", "airplane": "vehicle", "bus": "vehicle",
    "train": "vehicle", "truck": "vehicle", "boat": "vehicle",
    "traffic light": "object", "stop sign": "object",
    "bird": "animal", "cat": "animal", "dog": "animal",
    "horse": "animal", "sheep": "animal", "cow": "animal",
    "elephant": "animal", "bear": "animal", "zebra": "animal",
    "giraffe": "animal", "backpack": "object", "umbrella": "object",
    "handbag": "object", "tie": "clothing", "suitcase": "object",
    "bottle": "object", "wine glass": "object", "cup": "object",
    "fork": "object", "knife": "object", "spoon": "object",
    "bowl": "food", "banana": "food", "apple": "food",
    "sandwich": "food", "orange": "food", "broccoli": "food",
    "carrot": "food", "hot dog": "food", "pizza": "food",
    "donut": "food", "cake": "food", "chair": "furniture",
    "couch": "furniture", "bed": "furniture", "dining table": "furniture",
    "toilet": "object", "tv": "electronics", "laptop": "electronics",
    "mouse": "electronics", "remote": "electronics", "keyboard": "electronics",
    "cell phone": "electronics", "microwave": "electronics",
    "oven": "electronics", "refrigerator": "electronics",
    "book": "object", "clock": "object", "vase": "object",
    "scissors": "object", "teddy bear": "object", "toothbrush": "object",
    "potted plant": "nature",
}

CATEGORY_COLORS = {
    "person":      (255, 107, 53),
    "animal":      (52,  211, 153),
    "vehicle":     (96,  165, 250),
    "food":        (255, 215, 0),
    "object":      (167, 139, 250),
    "nature":      (0,   255, 136),
    "building":    (251, 146, 60),
    "electronics": (0,   212, 255),
    "clothing":    (244, 114, 182),
    "furniture":   (212, 180, 131),
    "other":       (148, 163, 184),
}


def get_category(label):
    return CATEGORY_MAP.get(label.lower(), "other")


def draw_boxes(image_np, detections):
    """Draw bounding boxes with custom colors on image."""
    img = image_np.copy()
    h, w = img.shape[:2]

    for det in detections:
        box   = det["box"]          # [x1, y1, x2, y2] normalized 0-1
        label = det["label"]
        conf  = det["confidence"]
        cat   = det["category"]

        x1 = int(box[0] * w)
        y1 = int(box[1] * h)
        x2 = int(box[2] * w)
        y2 = int(box[3] * h)

        color = CATEGORY_COLORS.get(cat, (148, 163, 184))  # RGB
        bgr   = (color[2], color[1], color[0])             # OpenCV uses BGR

        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)

        # Label background
        text  = f"{label}  {conf}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), bgr, -1)

        # Label text
        cv2.putText(img, text, (x1 + 5, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    return img


def numpy_to_base64(img_np):
    """Convert numpy BGR image to base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", img_np, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    with open(os.path.join(app.static_folder, "index.html")) as f:
        return f.read()


@app.route("/detect", methods=["POST"])
def detect():
    if model is None:
        return jsonify({"error": "Model not loaded. Install ultralytics."}), 500

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Read image
    img_bytes = file.read()
    pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_np    = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w      = img_np.shape[:2]

    # Run YOLOv8 inference
    results = model(img_np, conf=0.35, verbose=False)
    boxes   = results[0].boxes

    detections = []
    seen_labels = {}

    for box in boxes:
        xyxy  = box.xyxy[0].cpu().numpy()   # [x1, y1, x2, y2] pixels
        conf  = float(box.conf[0])
        cls   = int(box.cls[0])
        label = model.names[cls]
        cat   = get_category(label)

        # Normalize coords to 0-1
        norm_box = [
            round(float(xyxy[0]) / w, 4),
            round(float(xyxy[1]) / h, 4),
            round(float(xyxy[2]) / w, 4),
            round(float(xyxy[3]) / h, 4),
        ]

        # Track instances
        seen_labels[label] = seen_labels.get(label, 0) + 1
        instance = f"{label} #{seen_labels[label]}" if seen_labels[label] > 1 else label

        detections.append({
            "label":      instance,
            "base_label": label,
            "category":   cat,
            "confidence": round(conf * 100),
            "box":        norm_box,
        })

    # Sort by confidence descending
    detections.sort(key=lambda x: x["confidence"], reverse=True)

    # Draw annotated image
    annotated = draw_boxes(img_np, detections)
    annotated_b64 = numpy_to_base64(annotated)

    # Summary stats
    cat_counts = {}
    for d in detections:
        cat_counts[d["category"]] = cat_counts.get(d["category"], 0) + 1

    top_cat = max(cat_counts, key=cat_counts.get) if cat_counts else "none"
    avg_conf = round(sum(d["confidence"] for d in detections) / len(detections)) if detections else 0

    return jsonify({
        "detections":    detections,
        "annotated_img": annotated_b64,
        "total_objects": len(detections),
        "avg_confidence": avg_conf,
        "top_category":  top_cat,
        "category_counts": cat_counts,
        "image_size":    {"width": w, "height": h},
    })


if __name__ == "__main__":
    print("\n" + "═" * 50)
    print("  🔍 VisionAI - Object Detection App")
    print("  Open browser: http://127.0.0.1:5000")
    print("═" * 50 + "\n")
    app.run(debug=True, port=5000)
