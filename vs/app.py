from flask import Flask, render_template, request, jsonify
import base64
import torch
import cv2
import numpy as np
import threading
import time
from PIL import Image
from ultralytics import YOLO
from utils.detection import ObjectDetector
from utils.scene_description import SceneDescriber

app = Flask(__name__)

# --- PHASE 18: GPU Diagnostics & Setup ---    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Performance Optimization
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

print("-" * 30)
print(f"Torch Version: {torch.__version__}")
print(f"Device Selected: {device}")

if device.type == "cuda":
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA NOT AVAILABLE — Running on CPU")
print("-" * 30)

# Initialize YOLO model globally
yolo_model = YOLO("models/yolov8n.pt")

# Force model to device
yolo_model.to(device)

if device.type == "cuda":
    print("Optimizing YOLO for GPU (Half Precision)...")
    yolo_model.half()

# Initialize the detector once with the optimized model
detector = ObjectDetector(yolo_model=yolo_model)

# Initialize Scene Describer globally
scene_describer = SceneDescriber()

# State for scene description
last_scene_description = ""
last_scene_time = 0
scene_lock = threading.Lock()

@app.route('/')
def index():
    return render_template('index.html')

def get_scene_desc(pil_img):
    global last_scene_description, last_scene_time
    desc = scene_describer.describe(pil_img)
    with scene_lock:
        last_scene_description = desc
        last_scene_time = time.time()

@app.route('/process_frame', methods=['POST'])
def process_frame():
    """Receive, process, and return a single frame."""
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data'}), 400

    try:
        # Decode base64 image
        img_data = base64.b64decode(data['image'])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image'}), 400

        # Process the frame through the detection pipeline
        processed_frame, alert_message = detector.process_frame(frame)
        
        # --- PHASE 16: Scene Description (Every 7 Seconds) ---
        global last_scene_time, last_scene_description
        current_time = time.time()
        
        if current_time - last_scene_time >= 7:
            # Update time immediately to prevent multiple threads from starting
            with scene_lock:
                last_scene_time = current_time 
            
            # Convert to PIL for BLIP
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            
            # Run in separate thread
            threading.Thread(target=get_scene_desc, args=(pil_img,), daemon=True).start()

        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', processed_frame)
        processed_base64 = base64.b64encode(buffer).decode('utf-8')
        
        with scene_lock:
            current_desc = last_scene_description
            # Clear description after sending once or implement client-side debounce
            # For simplicity, we send it, and the client speaks it.
        
        return jsonify({
            'image': processed_base64,
            'alert': alert_message,
            'scene': current_desc
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Ensure templates folder exists
    import os
    if not os.path.exists('templates'):
        os.makedirs('templates')
        
    print("Starting Flask server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
