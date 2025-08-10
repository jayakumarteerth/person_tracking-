import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np

class ReidExtractor:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device)
        
        # Create model
        self.model = self.create_osnet()
        
        # Load weights
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            self.model.load_state_dict(state_dict)
            print("Loaded OSNet weights successfully")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Using randomly initialized weights")
        
        self.model = self.model.to(self.device).eval()
        
        # Create transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 256)),  # Width, Height
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
    
    def create_osnet(self):
        """Create a simplified OSNet architecture that outputs 512-dim features"""
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 512)  # Output 512-dimensional features
        )
        return model
    
    def extract(self, image):
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        image_tensor = self.transform(image_rgb)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(image_tensor)
        return features.cpu().numpy().flatten()