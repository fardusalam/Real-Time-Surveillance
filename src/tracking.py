"""
Multi-Person Tracking Module using ByteTrack
Maintains consistent IDs across frames
"""

import supervision as sv
import numpy as np

class PersonTracker:
    def __init__(self):
        """
        Initialize person tracker with ByteTrack algorithm
        """
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,  # Frames before losing track
            minimum_matching_threshold=0.8,
            frame_rate=30
        )
        
        self.active_tracks = set()
        print("[Tracking] ByteTrack initialized")
    
    def update(self, detections, confidences):
        """
        Update tracker with new detections
        
        Args:
            detections: numpy array of boxes [x1, y1, x2, y2]
            confidences: numpy array of confidence scores
        
        Returns:
            detections_sv: Supervision Detections object with tracker IDs
        """
        if len(detections) == 0:
            # No detections
            empty_detections = sv.Detections.empty()
            return self.tracker.update_with_detections(empty_detections)
        
        # Convert to supervision Detections format
        detections_sv = sv.Detections(
            xyxy=detections,
            confidence=confidences,
            class_id=np.zeros(len(detections), dtype=int)
        )
        
        # Update tracker
        detections_sv = self.tracker.update_with_detections(detections_sv)
        
        # Track new/lost persons
        if detections_sv.tracker_id is not None:
            current_ids = set(detections_sv.tracker_id)
            
            # New persons detected
            new_ids = current_ids - self.active_tracks
            for person_id in new_ids:
                print(f"[Tracking] New person detected: ID {person_id}")
            
            # Lost persons
            lost_ids = self.active_tracks - current_ids
            for person_id in lost_ids:
                print(f"[Tracking] Person lost: ID {person_id}")
            
            self.active_tracks = current_ids
        
        return detections_sv
    
    def get_tracked_persons(self, detections_sv):
        """
        Convert detections to list of person dictionaries
        
        Args:
            detections_sv: Supervision Detections object
        
        Returns:
            List of dicts with person info: {id, bbox, center, confidence}
        """
        if detections_sv.tracker_id is None or len(detections_sv.tracker_id) == 0:
            return []
        
        persons = []
        
        for i, track_id in enumerate(detections_sv.tracker_id):
            bbox = detections_sv.xyxy[i]
            x1, y1, x2, y2 = bbox
            
            person = {
                'id': int(track_id),
                'bbox': bbox,
                'center': ((x1 + x2) / 2, (y1 + y2) / 2),
                'confidence': float(detections_sv.confidence[i])
            }
            
            persons.append(person)
        
        return persons
    
    def get_active_ids(self):
        """Get currently active track IDs"""
        return self.active_tracks.copy()
    
    def reset(self):
        """Reset tracker"""
        self.tracker.reset()
        self.active_tracks = set()
        print("[Tracking] Tracker reset")


# ==================== TESTING ====================

if __name__ == '__main__':
    print("Testing Person Tracker...")
    
    from detection import PersonDetector
    import cv2
    
    # Initialize detector and tracker
    detector = PersonDetector()
    tracker = PersonTracker()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        exit()
    
    print("Press 'q' to quit")
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Detect persons
        boxes, confidences = detector.detect(frame)
        
        # Update tracker
        detections_sv = tracker.update(boxes, confidences)
        persons = tracker.get_tracked_persons(detections_sv)
        
        # Draw tracked persons
        for person in persons:
            x1, y1, x2, y2 = map(int, person['bbox'])
            person_id = person['id']
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw ID
            label = f"ID: {person_id}"
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw center point
            center = tuple(map(int, person['center']))
            cv2.circle(frame, center, 5, (0, 0, 255), -1)
        
        # Show stats
        cv2.putText(frame, f"Tracked: {len(persons)} persons | Frame: {frame_count}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Tracking Test', frame)
        
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
