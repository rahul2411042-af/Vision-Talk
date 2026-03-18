import cv2
from ultralytics import YOLO
import os
import torch
import numpy as np
from utils.classification import RiskClassifier
from utils.distance import DistanceEstimator
from utils.tts import VoiceAlerter

class ObjectDetector:
    def __init__(self, model_path='models/yolov8n.pt', use_classifier=True, yolo_model=None):
        """
        Initialize the YOLOv8 detector, RiskClassifier, DistanceEstimator, and VoiceAlerter.
        """
        if yolo_model:
            self.model = yolo_model
        else:
            # Ensure the directory exists
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            # Load the YOLOv8 nano model
            self.model = YOLO(model_path)
        
        # Initialize Components
        self.classifier = RiskClassifier() if use_classifier else None
        self.distance_estimator = DistanceEstimator(frame_height=480)
        
        # Performance Tracking
        self.frame_count = 0
        self.last_detections = []
        self.last_alert = ""
        
    def process_frame(self, frame):
        """
        Resize frame to 640x480, run inference every 2nd frame, and draw results.
        Returns the processed frame and alert message.
        """
        self.frame_count += 1
        # --- RESOLUTION MANAGEMENT (Phase 7) ---
        target_res = (1280, 720)
        # We can adjust based on external FPS feedback if needed, 
        # but for now we'll process at 720p if requested.
        frame_resized = cv2.resize(frame, target_res)
        h, w, _ = frame_resized.shape
        
        # --- ANALYSIS PHASE (Every 2nd Frame) ---
        if self.frame_count % 2 == 0:
            with torch.no_grad():
                # Process with high quality NMS/Confidence
                results = self.model(frame_resized, stream=True, conf=0.25)
            new_detections = []
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    yolo_label = r.names[cls]
                    x1, y1, x2, y2 = box.xyxy[0]
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Risk Classification
                    risk_label = ""
                    if self.classifier:
                        cx1, cy1 = max(0, ix1), max(0, iy1)
                        cx2, cy2 = min(w, ix2), min(h, iy2)
                        
                        if cx2 > cx1 and cy2 > cy1:
                            crop = frame_resized[cy1:cy2, cx1:cx2]
                            _, risk_label = self.classifier.classify_crop(crop)
                    
                    # Distance Estimation (Scaling factor for 720p vs 480p)
                    # Vertical distance heuristic (iy2 - iy1)
                    distance_label = self.distance_estimator.estimate(iy2 - iy1)
                    
                    new_detections.append({
                        'label': yolo_label,
                        'conf': conf,
                        'risk': risk_label,
                        'distance': distance_label,
                        'box': (ix1, iy1, ix2, iy2)
                    })
            
            self.last_detections = new_detections

            # Calculate new alert message
            new_alert = ""
            high_risk = [d for d in new_detections if "High" in d['risk']]
            if high_risk:
                dist_priority = {"Very Close": 0, "Moderate": 1, "Far": 2}
                high_risk.sort(key=lambda x: dist_priority.get(x['distance'], 3))
                top = high_risk[0]
                new_alert = f"Alert: {top['label']} {top['distance']}"
            
            self.last_alert = new_alert

        # --- DRAWING PHASE (Every Frame - Phase 3 & 8) ---
        for d in self.last_detections:
            ix1, iy1, ix2, iy2 = d['box']
            risk_label = d['risk']
            
            # Color logic (Premium Cyan/Red/Orange)
            color_bgr = (204, 255, 0) # Cyan #00ffcc
            if "High" in risk_label:
                color_bgr = (59, 59, 255) # Red #ff3b3b
            elif "Medium" in risk_label:
                color_bgr = (0, 170, 255) # Orange #ffaa00
            
            # Draw cinematic border
            cv2.rectangle(frame_resized, (ix1, iy1), (ix2, iy2), color_bgr, 2)
            
            # Phase 3: Clean Overlay box
            label_text = f"{d['label'].upper()} | {d['distance']}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
            
            # Glassmorphism/Dark background for label
            overlay_h = th + 15
            # Clamp coordinates to stay within frame
            y_start = max(0, iy1 - overlay_h)
            y_end = max(0, iy1)
            x_start = max(0, ix1)
            x_end = min(w, ix1 + tw + 10)
            
            if y_end > y_start and x_end > x_start:
                # Darken the area
                sub_img = frame_resized[y_start:y_end, x_start:x_end]
                rect = np.zeros(sub_img.shape, dtype=np.uint8)
                res = cv2.addWeighted(sub_img, 0.6, rect, 0.4, 0)
                frame_resized[y_start:y_end, x_start:x_end] = res
            
            cv2.putText(frame_resized, label_text, (x_start + 5, y_end - 7), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, color_bgr, 1, cv2.LINE_AA)
                
        return frame_resized, self.last_alert

if __name__ == "__main__":
    # Test script for local verification
    detector = ObjectDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
    else:
        print("Starting webcam... Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            processed_frame, alert = detector.process_frame(frame)
            
            # Display FPS (approximate)
            cv2.imshow('YOLOv8 Real-time Detection', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
