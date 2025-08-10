from deep_sort_realtime.deepsort_tracker import DeepSort

class Tracker:
    def __init__(self, reid_extractor):
        # Create the tracker with minimal valid parameters
        self.tracker = DeepSort(
            max_age=30,
            embedder=reid_extractor.extract,
            max_cosine_distance=0.4,
            nn_budget=100
        )
    
    def update(self, frame, detections):
        # Convert detections to [x1, y1, w, h]
        bbs = []
        for det in detections:
            x1, y1, x2, y2, conf, _ = det
            bbs.append(([x1, y1, x2-x1, y2-y1], conf, 'person'))
        
        return self.tracker.update_tracks(bbs, frame=frame)