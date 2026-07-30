# PPE Compliance Detection Web App

A Flask web application that detects Personal Protective Equipment (PPE) — hardhats, safety vests, and masks — in uploaded videos using a YOLOv8 object detection model. It draws bounding boxes on every frame, flags compliant vs. missing PPE, and displays an annotated video alongside a compliance summary.

## Features

- Upload a video (mp4, avi, mov, mkv, webm) through a simple web UI
- Frame-by-frame PPE detection using a YOLOv8 model trained on construction-site safety data
- Color-coded bounding boxes: **green** = PPE present, **red** = PPE violation, **orange** = other detected objects (person, vehicle, machinery, etc.)
- Annotated output video, playable directly in the browser
- Compliance dashboard: compliant detections, violations, overall compliance rate, and a per-class breakdown table

## Tech Stack

- **Backend:** Flask (Python)
- **Object Detection:** YOLOv8 (Ultralytics)
- **Video Processing:** OpenCV
- **Frontend:** HTML/CSS (Jinja2 templates)

## Detected Classes

| Compliant (green) | Violation (red) | Other (orange) |
|---|---|---|
| Hardhat | NO-Hardhat | Person |
| Mask | NO-Mask | Safety Cone |
| Safety Vest | NO-Safety Vest | machinery, vehicle |

## Project Structure

```
ppe_detection_app/
├── app.py                  # Flask app + YOLO detection logic
├── requirements.txt
├── models/
│   └── ppe_model.pt        # Pretrained YOLOv8 PPE detection weights
├── static/
│   ├── style.css
│   ├── uploads/            # Raw uploaded videos (gitignored)
│   └── outputs/            # Annotated output videos (gitignored)
└── templates/
    ├── index.html          # Upload page
    └── result.html         # Results / summary page
```

## Setup & Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/aadilshaikh1208/deepneuralai_task.git
   cd deepneuralai_task
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Recommended) Install ffmpeg** for reliable in-browser video playback:
   - Windows: `winget install ffmpeg`
   - Mac: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`

5. **Run the app**
   ```bash
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser, upload a video, and click **Run PPE Detection**.

## Notes

- Processing runs on CPU by default and takes real time (roughly a few minutes for a 1-minute clip). A CUDA-enabled GPU + PyTorch build will process significantly faster.
- The bundled model was trained on the Roboflow "Construction Site Safety" dataset, so it performs best on construction/workplace footage.
- This is a local development setup (`debug=True`, Flask's built-in server). For production, disable debug mode and serve behind a WSGI server such as Gunicorn or Waitress.

## License

For educational/demonstration purposes.