"""
Complete Pose Estimation Module using MediaPipe
Detects sitting vs standing posture with high accuracy
"""

import mediapipe as mp
import cv2
import numpy as np

class PoseEstimator:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize pose estimator with MediaPipe
        
        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # 0=lite, 1=full, 2=heavy
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        print("[Pose] MediaPipe Pose initialized")
    
    def estimate_posture(self, frame, bbox):
        """
        Estimate if person is sitting or standing
        
        Args:
            frame: Input frame (BGR)
            bbox: Bounding box [x1, y1, x2, y2]
        
        Returns:
            posture: 'SITTING', 'STANDING', or 'UNKNOWN'
        """
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # Add padding to bbox
            h, w = frame.shape[:2]
            pad = 10
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            
            # Crop person region
            person_crop = frame[y1:y2, x1:x2]
            
            if person_crop.size == 0:
                return 'UNKNOWN'
            
            # Convert BGR to RGB
            person_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.pose.process(person_rgb)
            
            if not results.pose_landmarks:
                return 'UNKNOWN'
            
            # Extract key landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Get landmark positions (normalized 0-1)
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
            
            # Check visibility (confidence that landmark is visible)
            if (left_shoulder.visibility < 0.5 or right_shoulder.visibility < 0.5 or
                left_hip.visibility < 0.5 or right_hip.visibility < 0.5):
                return 'UNKNOWN'
            
            # Calculate average Y positions
            shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            hip_y = (left_hip.y + right_hip.y) / 2
            knee_y = (left_knee.y + right_knee.y) / 2
            ankle_y = (left_ankle.y + right_ankle.y) / 2
            
            # Calculate body proportions
            torso_length = abs(hip_y - shoulder_y)
            upper_leg_length = abs(knee_y - hip_y)
            lower_leg_length = abs(ankle_y - knee_y)
            
            # Avoid division by zero
            if upper_leg_length < 0.01:
                return 'UNKNOWN'
            
            # Calculate leg bend ratio
            leg_bend_ratio = lower_leg_length / upper_leg_length
            
            # Calculate hip-knee angle
            hip_knee_angle = self._calculate_angle(
                (left_hip.x, left_hip.y),
                (left_knee.x, left_knee.y),
                (left_ankle.x, left_ankle.y)
            )
            
            # Classification logic
            # SITTING: knees bent (angle < 140°), legs contracted
            # STANDING: knees straight (angle > 150°), legs extended
            
            if hip_knee_angle < 140 and leg_bend_ratio < 1.2:
                posture = 'SITTING'
            elif hip_knee_angle > 150 and leg_bend_ratio > 0.8:
                posture = 'STANDING'
            else:
                # Additional heuristic: check knee position relative to hip
                if knee_y < hip_y + 0.15:  # Knees close to hip level
                    posture = 'SITTING'
                else:
                    posture = 'STANDING'
            
            return posture
        
        except Exception as e:
            print(f"[Pose] Error estimating posture: {e}")
            return 'UNKNOWN'
    
    def _calculate_angle(self, point1, point2, point3):
        """
        Calculate angle between three points
        
        Args:
            point1, point2, point3: Tuples of (x, y) coordinates
        
        Returns:
            angle: Angle in degrees
        """
        # Create vectors
        vector1 = np.array([point1[0] - point2[0], point1[1] - point2[1]])
        vector2 = np.array([point3[0] - point2[0], point3[1] - point2[1]])
        
        # Calculate angle
        cos_angle = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        
        return angle
    
    def draw_pose_landmarks(self, frame, bbox):
        """
        Draw pose landmarks on frame for visualization
        
        Args:
            frame: Input frame
            bbox: Bounding box [x1, y1, x2, y2]
        
        Returns:
            frame: Frame with landmarks drawn
        """
        try:
            x1, y1, x2, y2 = map(int, bbox)
            person_crop = frame[y1:y2, x1:x2]
            
            if person_crop.size == 0:
                return frame
            
            person_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            results = self.pose.process(person_rgb)
            
            if results.pose_landmarks:
                # Draw landmarks on cropped image
                self.mp_drawing.draw_landmarks(
                    person_crop,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
                )
            
            # Put cropped image back
            frame[y1:y2, x1:x2] = person_crop
            
        except Exception as e:
            print(f"[Pose] Error drawing landmarks: {e}")
        
        return frame
    
    def __del__(self):
        """Cleanup"""
        self.pose.close()


class PoseCache:
    """
    Cache pose estimations to avoid running on every frame
    Improves performance significantly
    """
    def __init__(self, cache_duration_frames=10):
        """
        Initialize pose cache
        
        Args:
            cache_duration_frames: How many frames to cache results
        """
        self.cache = {}  # {person_id: (posture, frame_count)}
        self.cache_duration = cache_duration_frames
    
    def get(self, person_id, current_frame):
        """
        Get cached posture if available and not expired
        
        Args:
            person_id: Person tracking ID
            current_frame: Current frame number
        
        Returns:
            posture: Cached posture or None if expired/missing
        """
        if person_id in self.cache:
            posture, cached_frame = self.cache[person_id]
            if current_frame - cached_frame < self.cache_duration:
                return posture
        return None
    
    def set(self, person_id, posture, current_frame):
        """
        Cache posture for person
        
        Args:
            person_id: Person tracking ID
            posture: Detected posture
            current_frame: Current frame number
        """
        self.cache[person_id] = (posture, current_frame)
    
    def remove(self, person_id):
        """Remove person from cache when they leave"""
        if person_id in self.cache:
            del self.cache[person_id]
    
    def clear(self):
        """Clear entire cache"""
        self.cache.clear()


# ==================== TESTING ====================

if __name__ == '__main__':
    print("Testing Pose Estimator...")
    
    # Initialize
    pose_estimator = PoseEstimator()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        exit()
    
    print("Stand and sit in front of camera to test")
    print("Press 'q' to quit")
    
    frame_count = 0
    pose_cache = PoseCache(cache_duration_frames=10)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        h, w = frame.shape[:2]
        
        # Use full frame as bbox for testing (simulating detection)
        bbox = [w//4, h//4, 3*w//4, 3*h//4]
        
        # Estimate posture (using cache)
        posture = pose_cache.get(1, frame_count)
        
        if posture is None:
            posture = pose_estimator.estimate_posture(frame, bbox)
            pose_cache.set(1, posture, frame_count)
            print(f"Frame {frame_count}: Posture = {posture}")
        
        # Draw bbox
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw posture label
        color = (0, 255, 0) if posture == 'STANDING' else (0, 100, 255) if posture == 'SITTING' else (128, 128, 128)
        cv2.putText(frame, f"Posture: {posture}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.imshow('Pose Estimation Test', frame)
        
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
