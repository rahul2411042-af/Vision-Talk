import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import cv2

class RiskClassifier:
    def __init__(self):
        # Load pretrained MobileNetV2
        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        self.model = mobilenet_v2(weights=weights)
        self.model.eval()
        
        # Standard ImageNet transforms
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Load ImageNet labels
        self.categories = weights.meta["categories"]
        
        # Define Risk Mapping
        self.risk_mapping = {
            'high': ['knife', 'gun', 'syringe', 'cleaver', 'dagger', 'pistol', 'revolver', 'rifle'],
            'medium': ['dog', 'cat', 'person', 'car', 'scissors', 'hammer', 'axe'],
            # Everything else defaults to 'low'
        }

    def get_risk_level(self, category):
        category = category.lower()
        if any(item in category for item in self.risk_mapping['high']):
            return "High Risk"
        if any(item in category for item in self.risk_mapping['medium']):
            return "Medium Risk"
        return "Low Risk"

    def classify_crop(self, frame_crop):
        """
        Takes a frame crop (OpenCV BGR), converts to PIL, runs classification, and returns risk level.
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Preprocess
            input_tensor = self.preprocess(pil_image)
            input_batch = input_tensor.unsqueeze(0)
            
            # Inference
            with torch.no_grad():
                output = self.model(input_batch)
            
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top_prob, top_catid = torch.topk(probabilities, 1)
            
            category = self.categories[top_catid]
            risk_level = self.get_risk_level(category)
            
            return category, risk_level
        except Exception as e:
            print(f"Classification error: {e}")
            return "Unknown", "Low Risk"
