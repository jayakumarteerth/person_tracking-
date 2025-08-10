import os
import requests
import yolov5

class Detector:
    def __init__(self, model_path, device='cuda'):
        # Ensure model exists
        if not os.path.exists(model_path):
            self.download_model(
                "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
                model_path
            )
            
        # Load model
        self.model = yolov5.load(model_path)
        self.model.conf = 0.7  # Confidence threshold
        self.model.iou = 0.45   # NMS IoU threshold
        self.model.classes = [0]  # Only person class

    def download_model(self, url, save_path):
        print(f"Downloading YOLOv5 model to {save_path}")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Download using requests
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded YOLOv5 model to {save_path}")

    def detect(self, image):
        # Perform inference
        results = self.model(image)
        
        # Return detections: [x1, y1, x2, y2, confidence, class]
        return results.xyxy[0].cpu().numpy()