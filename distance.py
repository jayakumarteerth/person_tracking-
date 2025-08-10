def analyze_position(frame, bbox):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    bbox_area = (x2 - x1) * (y2 - y1)
    
    # Edge proximity (10% threshold)
    edge_threshold = 0.1
    is_near_edge = (
        center_x < w * edge_threshold or
        center_x > w * (1 - edge_threshold) or
        center_y < h * edge_threshold or
        center_y > h * (1 - edge_threshold)
    )
    
    # Distance estimation (area-based)
    is_far = bbox_area / (w * h) < 0.02  # <2% of frame area
    
    return {
        'is_near_edge': is_near_edge,
        'is_far': is_far,
        'distance_metric': bbox_area / (w * h)
    }