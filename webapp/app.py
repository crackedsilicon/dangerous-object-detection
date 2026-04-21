"""
Web Application for Dangerous Object Detection
------------------------------------------------
As per the paper: "An easy-to-use web application was developed in which law 
enforcement agency users can upload videos extracted from the drone and perform 
the necessary checks to determine whether they contain any dangerous weapons."

This Flask app allows users to:
1. Choose video type (Color or IR)
2. Upload a video file
3. Run YOLOv5s detection on the video
4. View/download the processed video with detections
"""

import os
import sys
import uuid
import cv2
from flask import Flask, render_template, request, redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    UPLOAD_FOLDER, OUTPUT_FOLDER, ALLOWED_EXTENSIONS,
    MAX_CONTENT_LENGTH, MODELS_DIR, CLASS_NAMES,
    CONFIDENCE_THRESHOLD, WEBAPP_CONFIDENCE_THRESHOLD
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.urandom(32)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Global model reference
detection_model = None


WEAPON_ALIASES = {
    "knife": "knife",
    "pistol": "pistol",
    "gun": "gun",
    "handgun": "pistol",
    "revolver": "pistol",
    "firearm": "gun",
    "rifle": "gun",
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model(video_type="color"):
    """Load the YOLOv5s model (best performer from the paper)."""
    global detection_model
    from ultralytics import YOLO

    # Try to load our trained model, fall back to pretrained
    model_path = os.path.join(MODELS_DIR, "yolov5s_best.pt")
    if os.path.exists(model_path):
        detection_model = YOLO(model_path)
        print(f"[INFO] Loaded trained model: {model_path}")
    else:
        detection_model = YOLO("yolov5su.pt")
        print("[INFO] Using pretrained YOLOv5s model (no trained model found)")

    return detection_model


def build_weapon_class_map(model):
    """Map model class IDs to our canonical labels (knife, pistol, gun)."""
    class_map = {}
    for cls_id, cls_name in model.names.items():
        normalized = str(cls_name).strip().lower()
        if normalized in WEAPON_ALIASES:
            class_map[int(cls_id)] = WEAPON_ALIASES[normalized]

    # Fallback for custom models where names may be unavailable/unexpected.
    if not class_map and len(model.names) >= len(CLASS_NAMES):
        for idx, label in enumerate(CLASS_NAMES):
            class_map[idx] = label

    return class_map


def preprocess_frame(frame, video_type):
    """Apply a light IR-style enhancement for IR uploads before inference."""
    if video_type != "ir":
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def process_video(input_path, output_path, video_type="color"):
    """Process a video with object detection and save the result."""
    model = load_model(video_type)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return None, "Could not open video file"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    class_map = build_weapon_class_map(model)
    weapon_class_ids = sorted(class_map.keys())
    conf_threshold = WEBAPP_CONFIDENCE_THRESHOLD or CONFIDENCE_THRESHOLD

    detection_counts = {"knife": 0, "pistol": 0, "gun": 0}
    frames_with_detections = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        infer_frame = preprocess_frame(frame, video_type)
        if weapon_class_ids:
            results = model(infer_frame, conf=conf_threshold, classes=weapon_class_ids, verbose=False)
        else:
            results = model(infer_frame, conf=conf_threshold, verbose=False)

        if results and len(results[0].boxes) > 0:
            frame_has_weapon = False
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if cls_id not in class_map:
                    continue

                label = class_map[cls_id]
                frame_has_weapon = True

                # Count detections
                if label in detection_counts:
                    detection_counts[label] += 1

                # Draw bounding box
                color = (0, 0, 255) if label == "gun" else (0, 165, 255) if label == "pistol" else (0, 255, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"{label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                cv2.putText(frame, text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if frame_has_weapon:
                frames_with_detections += 1

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    summary = {
        "total_frames": frame_count,
        "frames_with_detections": frames_with_detections,
        "detection_counts": detection_counts,
        "video_type": video_type,
    }

    return summary, None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        flash("No video file selected", "error")
        return redirect(url_for("index"))

    file = request.files["video"]
    if file.filename == "":
        flash("No video file selected", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Invalid file type. Allowed: mp4, avi, mov, mkv, wmv", "error")
        return redirect(url_for("index"))

    video_type = request.form.get("video_type", "color")

    # Save uploaded file with unique name
    unique_id = str(uuid.uuid4())[:8]
    filename = secure_filename(file.filename)
    base, ext = os.path.splitext(filename)
    input_filename = f"{unique_id}_{base}{ext}"
    output_filename = f"{unique_id}_{base}_detected.mp4"

    input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
    output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)

    file.save(input_path)

    # Process video
    summary, error = process_video(input_path, output_path, video_type)

    if error:
        flash(f"Error processing video: {error}", "error")
        return redirect(url_for("index"))

    # Clean up uploaded file
    try:
        os.remove(input_path)
    except OSError:
        pass

    return render_template("results.html",
                           summary=summary,
                           output_filename=output_filename,
                           video_type=video_type)


@app.route("/download/<filename>")
def download_file(filename):
    safe_filename = secure_filename(filename)
    file_path = os.path.join(app.config["OUTPUT_FOLDER"], safe_filename)
    if not os.path.exists(file_path):
        flash("File not found", "error")
        return redirect(url_for("index"))
    return send_file(file_path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
