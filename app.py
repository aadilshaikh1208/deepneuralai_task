"""
PPE Detection Web Application
------------------------------
Flask app that lets a user upload a video, runs a YOLOv8 object detection
model over every frame to find PPE items (helmet, vest, gloves, mask, etc.),
draws bounding boxes on the video, and shows a compliance summary.

Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import uuid
import subprocess
from collections import defaultdict

import cv2
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "models", "ppe_model.pt")

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB upload limit

VIOLATION_CLASSES = {
    "no-hardhat", "no-mask", "no-safety vest",
}

COMPLIANT_CLASSES = {
    "hardhat", "mask", "safety vest",
}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = "change-this-secret-key"  # needed for flash messages

# ----------------------------------------------------------------------
# LOAD MODEL ONCE AT STARTUP (not per-request -- much faster)
# ----------------------------------------------------------------------
print(f"Loading YOLO model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("Model classes:", model.names)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def classify_label(label: str) -> str:
    """Map a raw model class name to 'compliant', 'violation', or 'other'."""
    lbl = label.lower().strip()
    if lbl in VIOLATION_CLASSES:
        return "violation"
    if lbl in COMPLIANT_CLASSES:
        return "compliant"
    return "other"


def process_video(input_path: str, output_path: str, conf_threshold: float = 0.4):
    """
    Runs YOLO detection frame-by-frame on the input video, draws annotated
    boxes, writes an annotated output video, and returns a summary dict.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # mp4v is broadly compatible for writing; we re-encode to H.264 afterwards
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    temp_output = output_path.replace(".mp4", "_raw.mp4")
    writer = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

    class_counts = defaultdict(int)          # raw detection counts by class
    compliant_count = 0
    violation_count = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % 10 == 0 or frame_idx == 1:
            print(f"Processing frame {frame_idx}/{total_frames}", flush=True)

        results = model(frame, conf=conf_threshold, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            category = classify_label(label)
            if category == "violation":
                color = (0, 0, 255)       # red (BGR)
                violation_count += 1
            elif category == "compliant":
                color = (0, 200, 0)       # green
                compliant_count += 1
            else:
                color = (255, 165, 0)     # orange for "other" (e.g. 'person')

            class_counts[label] += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, text, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(frame)

    cap.release()
    writer.release()

    # Re-encode with ffmpeg to H.264 so the video plays in-browser reliably.
    # Falls back to the raw file if ffmpeg isn't installed.
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_output, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", output_path],
            check=True, capture_output=True
        )
        os.remove(temp_output)
    except (subprocess.CalledProcessError, FileNotFoundError):
        os.rename(temp_output, output_path)

    total_detections = compliant_count + violation_count
    compliance_rate = (
        round((compliant_count / total_detections) * 100, 1)
        if total_detections > 0 else 0.0
    )

    summary = {
        "total_frames": total_frames,
        "class_counts": dict(class_counts),
        "compliant_count": compliant_count,
        "violation_count": violation_count,
        "compliance_rate": compliance_rate,
    }
    return summary


# ----------------------------------------------------------------------
# ROUTES
# ----------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        flash("No file part in the request.")
        return redirect(url_for("index"))

    file = request.files["video"]
    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload mp4, avi, mov, mkv, or webm.")
        return redirect(url_for("index"))

    unique_id = uuid.uuid4().hex
    filename = secure_filename(file.filename)
    input_filename = f"{unique_id}_{filename}"
    input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
    file.save(input_path)

    output_filename = f"{unique_id}_annotated.mp4"
    output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)

    try:
        summary = process_video(input_path, output_path)
    except Exception as exc:
        flash(f"Error processing video: {exc}")
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        video_file=output_filename,
        summary=summary,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
