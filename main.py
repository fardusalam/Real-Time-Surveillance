"""
Main Integration Script - Office Activity Monitoring System
Orchestrates all modules: Detection → Tracking → Pose → Zones → Logging
"""

import cv2
import numpy as np
import argparse
import yaml
import time
from datetime import datetime
import logging

# Import custom modules
from src.detection import PersonDetector
from src.tracking import PersonTracker
from src.pose import PoseEstimator, PoseCache
from src.zones import ZoneMonitor
from src.logger import ActivityLogger

# ==================== LOGGING SETUP ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/system.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# ==================== MAIN SYSTEM CLASS ====================

class OfficeMonitor:
    def __init__(self, config_path='config.yaml'):
        """Initialize office monitoring system"""
        
        logger.info("Initializing Office Monitor System...")
        
        # Load configuration
        self.config = self.load_config(config_path)
        
        # Initialize modules
        logger.info("Loading detection model...")
        self.detector = PersonDetector(
            model_path=self.config['models']['detection_model'],
            confidence=self.config['models']['detection_confidence']
        )
        
        logger.info("Initializing tracker...")
        self.tracker = PersonTracker()
        
        logger.info("Loading pose estimator...")
        self.pose_estimator = PoseEstimator()
        
        logger.info("Loading zone monitor...")
        self.zone_monitor = ZoneMonitor(
            config_path=self.config['zones']['config_file']
        )
        
        logger.info("Connecting to database...")
        self.activity_logger = ActivityLogger(
            db_path=self.config['database']['path']
        )
        
        # Register zone event callback
        self.zone_monitor.register_callback(self.on_zone_event)
        
        # State tracking
        self.frame_count = 0
        self.fps = 0
        self.pose_cache = PoseCache(
            cache_duration_frames=self.config['models']['pose_update_interval']
        )
        self.active_persons = set()
        
        # Performance tracking
        self.last_fps_time = time.time()
        self.fps_frame_count = 0
        
        logger.info("✅ System initialized successfully!")
    
    def load_config(self, config_path):
        """Load configuration from YAML"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return self.get_default_config()
    
    def get_default_config(self):
        """Return default configuration"""
        return {
            'system': {
                'fps_target': 20,
                'video_source': 0,
                'gpu_enabled': True
            },
            'models': {
                'detection_model': 'yolov8n.pt',
                'detection_confidence': 0.5,
                'pose_update_interval': 10
            },
            'zones': {
                'config_file': 'data/zones/zone_config.json'
            },
            'database': {
                'path': 'data/activity.db'
            }
        }
    
    def on_zone_event(self, event):
        """Callback for zone entry/exit events"""
        try:
            # Log to database
            self.activity_logger.log_zone_event(
                person_id=event['person_id'],
                zone_name=event['zone'],
                event_type=event['type'],
                duration=event.get('duration')
            )
            
            # Console log
            logger.info(f"[ZONE] Person {event['person_id']} {event['type']} {event['zone']}")
        
        except Exception as e:
            logger.error(f"Error logging zone event: {e}")
    
    def process_frame(self, frame):
        """
        Main processing pipeline
        
        Pipeline:
        1. Detect persons
        2. Track with IDs
        3. Check zones
        4. Estimate pose (every N frames)
        5. Log activities
        6. Draw annotations
        """
        
        start_time = time.time()
        
        # 1. DETECTION
        detections, confidences = self.detector.detect(frame)
        
        if len(detections) == 0:
            # No persons detected
            self.zone_monitor.draw_zones(frame)
            return frame
        
        # 2. TRACKING
        detections_sv = self.tracker.update(detections, confidences)
        persons = self.tracker.get_tracked_persons(detections_sv)
        
        # Track active persons
        current_ids = set([p['id'] for p in persons])
        
        # Handle new persons
        new_persons = current_ids - self.active_persons
        for person_id in new_persons:
            self.activity_logger.log_person(person_id)
            logger.info(f"[NEW] Person {person_id} detected")
        
        # Handle lost persons
        lost_persons = self.active_persons - current_ids
        for person_id in lost_persons:
            self.zone_monitor.remove_person(person_id)
            self.pose_cache.remove(person_id)
            logger.info(f"[LOST] Person {person_id} disappeared")
        
        self.active_persons = current_ids
        
        # 3. PROCESS EACH PERSON
        for person in persons:
            person_id = person['id']
            bbox = person['bbox']
            center = person['center']
            
            # Check zones (every frame)
            current_zone = self.zone_monitor.check_zones(person_id, center)
            
            # Estimate pose (every N frames)
            posture = self.pose_cache.get(person_id, self.frame_count)
            
            if posture is None:
                posture = self.pose_estimator.estimate_posture(frame, bbox)
                self.pose_cache.set(person_id, posture, self.frame_count)
                
                # Log posture if in a zone
                if current_zone:
                    self.activity_logger.log_posture(
                        person_id=person_id,
                        zone_name=current_zone,
                        posture=posture
                    )
            
            # Draw person annotation
            self.draw_person(frame, person, posture, current_zone)
        
        # 4. DRAW ZONES
        self.zone_monitor.draw_zones(frame)
        
        # 5. UPDATE FPS
        self.update_fps()
        
        # 6. DRAW SYSTEM INFO
        self.draw_system_info(frame)
        
        # Increment frame counter
        self.frame_count += 1
        
        # Log processing time
        process_time = (time.time() - start_time) * 1000
        if process_time > 100:  # Warn if >100ms
            logger.warning(f"Slow frame processing: {process_time:.1f}ms")
        
        return frame
    
    def draw_person(self, frame, person, posture, zone):
        """Draw bounding box and info for person"""
        x1, y1, x2, y2 = map(int, person['bbox'])
        person_id = person['id']
        
        # Color based on posture
        if posture == 'SITTING':
            color = (0, 100, 255)  # Orange
        elif posture == 'STANDING':
            color = (0, 255, 0)  # Green
        else:
            color = (128, 128, 128)  # Gray
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label
        label = f"ID:{person_id} | {posture}"
        if zone:
            label += f" | {zone}"
        
        # Draw label background
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_w, label_h = label_size
        
        cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1 + 5, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw center point
        center_x, center_y = map(int, person['center'])
        cv2.circle(frame, (center_x, center_y), 5, color, -1)
    
    def draw_system_info(self, frame):
        """Draw system information overlay"""
        h, w = frame.shape[:2]
        
        # Info background
        info_bg = np.zeros((80, 300, 3), dtype=np.uint8)
        info_bg[:] = (0, 0, 0)
        
        # Add transparency
        alpha = 0.7
        frame[10:90, w-310:w-10] = cv2.addWeighted(
            frame[10:90, w-310:w-10], 1-alpha,
            info_bg, alpha, 0
        )
        
        # Draw info text
        info_lines = [
            f"FPS: {self.fps:.1f}",
            f"Persons: {len(self.active_persons)}",
            f"Frame: {self.frame_count}",
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        ]
        
        y_offset = 30
        for line in info_lines:
            cv2.putText(frame, line, (w-295, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
    
    def update_fps(self):
        """Calculate FPS"""
        self.fps_frame_count += 1
        
        if self.fps_frame_count >= 30:  # Update every 30 frames
            current_time = time.time()
            elapsed = current_time - self.last_fps_time
            self.fps = self.fps_frame_count / elapsed
            
            self.last_fps_time = current_time
            self.fps_frame_count = 0
    
    def run(self, source=None, display=True, save_output=False, output_path='output.avi'):
        """
        Start monitoring
        
        Args:
            source: Video source (0 for webcam, file path for video)
            display: Show video window
            save_output: Save processed video
            output_path: Path to save output video
        """
        
        if source is None:
            source = self.config['system']['video_source']
        
        logger.info(f"Starting monitoring from source: {source}")
        
        # Open video capture
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video source: {source}")
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Video: {width}x{height} @ {original_fps} FPS")
        
        # Video writer for saving output
        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))
            logger.info(f"Saving output to: {output_path}")
        
        try:
            logger.info("🚀 Monitoring started. Press 'q' to quit.")
            
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    logger.warning("End of video or read error")
                    break
                
                # Process frame
                output_frame = self.process_frame(frame)
                
                # Save frame
                if writer:
                    writer.write(output_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Office Activity Monitor', output_frame)
                    
                    # Handle key press
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        logger.info("Quit signal received")
                        break
                    elif key == ord('s'):
                        # Save snapshot
                        snapshot_path = f"data/snapshots/snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        cv2.imwrite(snapshot_path, output_frame)
                        logger.info(f"Snapshot saved: {snapshot_path}")
                    elif key == ord('p'):
                        # Pause
                        logger.info("Paused. Press any key to continue...")
                        cv2.waitKey(0)
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        except Exception as e:
            logger.error(f"Error during monitoring: {e}", exc_info=True)
        
        finally:
            # Cleanup
            logger.info("Cleaning up...")
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            
            logger.info(f"✅ Monitoring stopped. Processed {self.frame_count} frames.")
    
    def run_headless(self, source=None, duration_seconds=None):
        """
        Run without display (for server deployment)
        
        Args:
            source: Video source
            duration_seconds: Run for specific duration (None = infinite)
        """
        
        logger.info("Starting headless monitoring...")
        
        if source is None:
            source = self.config['system']['video_source']
        
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video source: {source}")
            return
        
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    logger.warning("Video stream ended")
                    break
                
                # Process frame
                self.process_frame(frame)
                
                # Check duration
                if duration_seconds:
                    elapsed = time.time() - start_time
                    if elapsed >= duration_seconds:
                        logger.info(f"Duration limit reached: {duration_seconds}s")
                        break
                
                # Log stats every 100 frames
                if self.frame_count % 100 == 0:
                    logger.info(f"Processed {self.frame_count} frames | FPS: {self.fps:.1f} | Active persons: {len(self.active_persons)}")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            cap.release()
            logger.info("Headless monitoring stopped")


# ==================== CLI INTERFACE ====================

def main():
    """Command-line interface"""
    
    parser = argparse.ArgumentParser(description='Office Activity Monitoring System')
    
    parser.add_argument(
        '--source',
        type=str,
        default=None,
        help='Video source (0 for webcam, path for video file)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Run without video display (headless mode)'
    )
    
    parser.add_argument(
        '--save-output',
        action='store_true',
        help='Save processed video'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output.avi',
        help='Output video path'
    )
    
    parser.add_argument(
        '--duration',
        type=int,
        default=None,
        help='Run for specific duration (seconds)'
    )
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number
    source = args.source
    if source and source.isdigit():
        source = int(source)
    
    # Initialize system
    monitor = OfficeMonitor(config_path=args.config)
    
    # Run
    if args.no_display:
        monitor.run_headless(source=source, duration_seconds=args.duration)
    else:
        monitor.run(
            source=source,
            display=True,
            save_output=args.save_output,
            output_path=args.output
        )


if __name__ == '__main__':
    main()

        