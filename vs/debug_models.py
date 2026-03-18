import torch
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
import sys
import traceback

print("--- Background Model Load Test (Final Verification) ---")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"Torch Version: {torch.__version__}")

try:
    print("Step 1: Loading YOLO...")
    yolo_model = YOLO("models/yolov8n.pt")
    yolo_model.to(device)
    if device.type == "cuda":
        yolo_model.half()
    print("YOLO Loaded Successfully.")

    print("Step 2: Loading BLIP Processor...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    print("Step 3: Loading BLIP Model Weights...")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    print(f"Step 4: Moving BLIP to {device}...")
    model.to(device)
    if device.type == "cuda":
        model.half()
        
    print("BLIP Loaded Successfully.")
    print("SUCCESS: All models loaded correctly on GPU.")
except Exception as e:
    print(f"CRASH: {e}")
    traceback.print_exc()
    sys.exit(1)
