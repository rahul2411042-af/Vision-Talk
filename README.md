# Intelligent Blind Assistance System

This project is a real-time AI vision assistant built with Flask, YOLOv8, and BLIP. It captures camera frames in the browser, sends them to a Python backend for processing, detects nearby objects, estimates relative distance, and returns spoken scene context to help users understand their surroundings.

## Features

- Real-time object detection using YOLOv8 nano.
- Relative distance estimation from bounding-box size.
- Risk labeling for detected objects using MobileNetV2-based classification.
- Scene captioning with BLIP for periodic environment summaries.
- Browser-based voice feedback using the Web Speech API.
- CUDA-aware startup with optional GPU acceleration.
- Simple Flask API and browser UI for live camera streaming.

## Tech Stack

- Python
- Flask
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- Transformers (BLIP image captioning)
- NumPy
- Pillow

## Project Layout

```text
mini_project/
|-- README.md
|-- models/
|-- templates/
`-- vs/
    |-- app.py
    |-- requirements.txt
    |-- GPU_SETUP.md
    |-- accuracy_comparison.py
    |-- fps_test.py
    |-- models/
    |-- plots/
    |-- static/
    |-- templates/
    `-- utils/
```

The active Flask application lives in the `vs/` folder. Run the backend from that directory so relative paths such as `models/yolov8n.pt` resolve correctly.

## Requirements

- Python 3.10 or newer recommended.
- A webcam or phone camera exposed to the browser.
- Internet access on first run to download pretrained Hugging Face BLIP assets if they are not already cached.
- Optional NVIDIA GPU for faster inference.

## Installation

Open a terminal in `vs/` and create or activate a virtual environment.

```powershell
cd vs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you want CUDA acceleration, follow the instructions in `vs/GPU_SETUP.md` before launching the app.

## Running the App

Start the Flask server from the `vs/` directory:

```powershell
cd vs
.\.venv\Scripts\Activate.ps1
python app.py
```

Then open:

```text
http://localhost:5000
```

Click `INITIALIZE AI`, allow camera access in the browser, and the system will begin processing frames.

## How It Works

1. The frontend captures frames from the browser camera.
2. Each frame is JPEG-compressed and sent to `/process_frame`.
3. The backend runs YOLOv8 detection and overlays bounding boxes.
4. Each detected crop is passed through a risk classifier.
5. Distance is estimated heuristically from bounding-box height.
6. Every few seconds, BLIP generates a scene description.
7. The frontend speaks alerts and scene summaries using browser speech synthesis.

## API

### `GET /`

Serves the web interface.

### `POST /process_frame`

Accepts JSON in this format:

```json
{
  "image": "<base64-jpeg-data>"
}
```

Returns JSON with the processed frame and current alerts:

```json
{
  "image": "<base64-jpeg-data>",
  "alert": "Alert: person Very Close",
  "scene": "a person standing in a room"
}
```

## Utility Scripts

- `python fps_test.py`: runs a local webcam FPS test with on-screen metrics.
- `python accuracy_comparison.py`: generates comparison charts in `vs/plots/`.
- `python debug_models.py`: useful for model-loading diagnostics if present in your workflow.

## Notes

- The YOLO model file expected by the app is `vs/models/yolov8n.pt`.
- Scene captioning can add startup latency because BLIP is loaded at launch.
- The main web app uses browser speech synthesis. `pyttsx3` is present for Python-side voice utilities and tests.
- If CUDA is unavailable, the application falls back to CPU execution.

## Troubleshooting

- If the server starts but detection is slow, verify whether PyTorch is using CUDA.
- If the browser camera does not start, check site camera permissions and confirm no other app is holding the webcam.
- If BLIP fails to load on first run, confirm network access for Hugging Face model downloads.
- If the model path fails, make sure you launched the app from `vs/`.

## Future Improvements

- Replace heuristic distance estimation with calibrated monocular depth or stereo depth.
- Add model warmup and batching controls for lower latency.
- Persist alerts and scene history for analytics or debugging.
- Add automated tests for API and utility modules.