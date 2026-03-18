import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import threading

class SceneDescriber:
    def __init__(self):
        # Explicit device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading BLIP model on {self.device}...")
        
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
        # Force model to device
        self.model.to(self.device)
        
        if self.device.type == "cuda":
            self.model.half()
            
        self.lock = threading.Lock()

    def describe(self, pil_image):
        """Generates a caption for the given PIL image."""
        try:
            with self.lock:
                inputs = self.processor(pil_image, return_tensors="pt").to(self.device)
                
                if self.device == "cuda":
                    # Match precision
                    inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

                with torch.no_grad():
                    out = self.model.generate(**inputs)
                
                caption = self.processor.decode(out[0], skip_special_tokens=True)
                return caption
        except Exception as e:
            print(f"Scene description error: {e}")
            return ""
