class DistanceEstimator:
    def __init__(self, frame_height=480):
        self.frame_height = frame_height

    def estimate(self, bbox_height):
        """
        Estimate distance based on the ratio of bounding box height to frame height.
        Rules:
        - Large box (ratio > 0.6) -> Very Close
        - Medium box (0.3 <= ratio <= 0.6) -> Moderate
        - Small box (ratio < 0.3) -> Far
        """
        ratio = bbox_height / self.frame_height
        
        if ratio > 0.6:
            return "Very Close"
        elif ratio >= 0.3:
            return "Moderate"
        else:
            return "Far"
