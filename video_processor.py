import cv2
import numpy as np
from threading import Thread
from PyQt5.QtCore import pyqtSignal, QObject
from .distance import analyze_position

class VideoProcessor(QObject):
    update_frame = pyqtSignal(np.ndarray)
    search_complete = pyqtSignal(list)
    progress_updated = pyqtSignal(int)
    
    def __init__(self, detector, reid_extractor, tracker, query_features):
        super().__init__()
        self.detector = detector
        self.reid_extractor = reid_extractor
        self.tracker = tracker
        self.query_features = query_features
        self.running = False
        self.threshold = 0.7
        self.results = []
    
    def process_video(self, video_source):
        self.running = True
        self.results = []
        
        if isinstance(video_source, int):
            cap = cv2.VideoCapture(video_source)
        else:
            cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            self.search_complete.emit([])
            return
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current_frame = 0
        
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_frame += 1
            self.progress_updated.emit(int(current_frame / frame_count * 100))
            
            # Detect people
            detections = self.detector.detect(frame)
            if len(detections) == 0:
                self.update_frame.emit(frame)
                continue
            
            # Track people
            tracks = self.tracker.update(frame, detections)
            
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                bbox = track.to_ltrb()  # [x1, y1, x2, y2]
                crop = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
                
                if crop.size == 0 or min(crop.shape[:2]) < 20:
                    continue
                
                # Extract features
                features = self.reid_extractor.extract(crop)
                
                # Compare with query
                similarity = np.dot(self.query_features, features)
                
                if similarity > self.threshold:
                    position = analyze_position(frame, bbox)
                    self.results.append({
                        "frame": current_frame,
                        "track_id": track.track_id,
                        "similarity": float(similarity),
                        "position": position,
                        "bbox": [float(x) for x in bbox]
                    })
                    
                    # Draw bounding box
                    color = (0, 255, 0) if not position['is_far'] else (0, 0, 255)
                    cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), 
                                 (int(bbox[2]), int(bbox[3])), color, 2)
                    label = f"Match: {similarity:.2f}"
                    cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            self.update_frame.emit(frame)
        
        cap.release()
        self.search_complete.emit(self.results)
        self.running = False
    
    def stop(self):
        self.running = False