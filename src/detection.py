"""
Person Detection Module using YOLOv8
Detects persons in video frames with high accuracy
"""

from ultralytics import YOLO
import cv2
import numpy as np
import torch

class PersonDetector:
    def __init__(self, model_path='yolov8n.pt', confidence=0.5):
        """
        Initialize person detector
        
        Args:
            model_path: Path to YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt)
            confidence: Confidence threshold for detection (0.0-1.0)
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        
        # Check GPU availability
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[Detection] Using device: {self.device}")
        
        if self.device == 'cuda':
            print(f"[Detection] GPU: {torch.cuda.get_device_name(0)}")
    
    def detect(self, frame):
        """
        Detect persons in frame
        
        Args:
            frame: Input frame (BGR format from OpenCV)
        
        Returns:
            boxes: numpy array of bounding boxes [x1, y1, x2, y2]
            confidences: numpy array of confidence scores
        """
        # Run YOLO detection
        # classes=[0] filters for 'person' class only
        results = self.model(
            frame,
            classes=[0],  # Person class
            conf=self.confidence,
            verbose=False,
            device=self.device
        )[0]
        
        # Extract boxes and confidences
        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            confidences = results.boxes.conf.cpu().numpy()
        else:
            boxes = np.array([])
            confidences = np.array([])
        
        return boxes, confidences
    
    def detect_and_draw(self, frame, draw_boxes=True):
        """
        Detect persons and draw bounding boxes on frame
        
        Args:
            frame: Input frame
            draw_boxes: Whether to draw boxes on frame
        
        Returns:
            frame: Annotated frame
            boxes: Detected bounding boxes
            confidences: Detection confidences
        """
        boxes, confidences = self.detect(frame)
        
        if draw_boxes and len(boxes) > 0:
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = map(int, box)
                
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"Person {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame, boxes, confidences


# ==================== TESTING ====================

if __name__ == '__main__':
    print("Testing Person Detector...")
    
    # Initialize detector
    detector = PersonDetector(model_path='yolov8n.pt', confidence=0.5)
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        exit()
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Detect and draw
        annotated_frame, boxes, confidences = detector.detect_and_draw(frame)
        
        # Show result
        cv2.putText(annotated_frame, f"Detected: {len(boxes)} persons",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Person Detection Test', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
