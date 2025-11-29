# src/zones.py
import cv2
import json
import numpy as np
from datetime import datetime
from shapely.geometry import Point, Polygon

class ZoneMonitor:
    def __init__(self, config_path='data/zones/zone_config.json'):
        self.zones = self.load_zones(config_path)
        self.person_in_zone = {}  # {person_id: (zone_name, entry_time)}
        self.event_callbacks = []
    
    def load_zones(self, config_path):
        """Load zone definitions from JSON"""
        try:
            with open(config_path, 'r') as f:
                zones_data = json.load(f)
            
            zones = {}
            for zone_name, zone_info in zones_data.items():
                zones[zone_name] = {
                    'polygon': Polygon(zone_info['coordinates']),
                    'color': tuple(zone_info.get('color', [0, 255, 0]))
                }
            return zones
        except FileNotFoundError:
            print(f"[WARNING] Zone config not found: {config_path}")
            return {}
    
    def check_zones(self, person_id, center_point):
        """
        Check if person is in any zone and log entry/exit events
        """
        point = Point(center_point)
        current_zone = None
        
        # Find which zone person is in
        for zone_name, zone_data in self.zones.items():
            if zone_data['polygon'].contains(point):
                current_zone = zone_name
                break
        
        # Check for zone changes
        if person_id in self.person_in_zone:
            prev_zone, entry_time = self.person_in_zone[person_id]
            
            if current_zone != prev_zone:
                # EXIT previous zone
                exit_time = datetime.now()
                duration = (exit_time - entry_time).total_seconds()
                
                event = {
                    'type': 'EXIT',
                    'person_id': person_id,
                    'zone': prev_zone,
                    'timestamp': exit_time,
                    'duration': duration
                }
                self._trigger_event(event)
                
                # ENTER new zone (if any)
                if current_zone:
                    entry_time = datetime.now()
                    self.person_in_zone[person_id] = (current_zone, entry_time)
                    
                    event = {
                        'type': 'ENTER',
                        'person_id': person_id,
                        'zone': current_zone,
                        'timestamp': entry_time
                    }
                    self._trigger_event(event)
                else:
                    del self.person_in_zone[person_id]
        
        elif current_zone:
            # First time seeing person in a zone
            entry_time = datetime.now()
            self.person_in_zone[person_id] = (current_zone, entry_time)
            
            event = {
                'type': 'ENTER',
                'person_id': person_id,
                'zone': current_zone,
                'timestamp': entry_time
            }
            self._trigger_event(event)
        
        return current_zone
    
    def get_person_zone(self, person_id):
        """Get current zone of person"""
        if person_id in self.person_in_zone:
            return self.person_in_zone[person_id][0]
        return None
    
    def register_callback(self, callback):
        """Register function to be called on zone events"""
        self.event_callbacks.append(callback)
    
    def _trigger_event(self, event):
        """Trigger all registered callbacks"""
        for callback in self.event_callbacks:
            callback(event)
    
    def draw_zones(self, frame):
        """Draw zone overlays on frame"""
        overlay = frame.copy()
        
        for zone_name, zone_data in self.zones.items():
            coords = np.array(zone_data['polygon'].exterior.coords, dtype=np.int32)
            
            # Draw filled polygon (semi-transparent)
            cv2.fillPoly(overlay, [coords], zone_data['color'])
            
            # Draw border
            cv2.polylines(frame, [coords], True, zone_data['color'], 2)
            
            # Draw zone label
            centroid = zone_data['polygon'].centroid
            cv2.putText(frame, zone_name, 
                       (int(centroid.x), int(centroid.y)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        return frame
    
    def remove_person(self, person_id):
        """Clean up when person leaves frame"""
        if person_id in self.person_in_zone:
            zone, entry_time = self.person_in_zone[person_id]
            exit_time = datetime.now()
            duration = (exit_time - entry_time).total_seconds()
            
            event = {
                'type': 'EXIT',
                'person_id': person_id,
                'zone': zone,
                'timestamp': exit_time,
                'duration': duration
            }
            self._trigger_event(event)
            
            del self.person_in_zone[person_id]


# Zone creation tool
def create_zones_interactive(video_source=0):
    """
    Interactive tool to define zones by clicking on video frame
    Instructions:
    - Click to add points to polygon
    - Press 's' to save current zone
    - Press 'r' to reset current zone
    - Press 'q' to quit
    """
    cap = cv2.VideoCapture(video_source)
    ret, frame = cap.read()
    if not ret:
        print("Failed to read video source")
        return
    
    zones = {}
    current_zone_name = None
    current_points = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal current_points
        
        if event == cv2.EVENT_LBUTTONDOWN:
            current_points.append([x, y])
            print(f"Point added: ({x}, {y})")
    
    cv2.namedWindow('Zone Creator')
    cv2.setMouseCallback('Zone Creator', mouse_callback)
    
    print("\n=== Zone Creator ===")
    print("Commands:")
    print("  Left Click: Add point to polygon")
    print("  's': Save current zone")
    print("  'r': Reset current zone")
    print("  'q': Quit and save all zones")
    print("====================\n")
    
    while True:
        display_frame = frame.copy()
        
        # Draw current points
        for i, point in enumerate(current_points):
            cv2.circle(display_frame, tuple(point), 5, (0, 255, 0), -1)
            if i > 0:
                cv2.line(display_frame, tuple(current_points[i-1]), 
                        tuple(point), (0, 255, 0), 2)
        
        # Draw existing zones
        for zone_name, zone_data in zones.items():
            coords = np.array(zone_data['coordinates'], dtype=np.int32)
            cv2.polylines(display_frame, [coords], True, zone_data['color'], 2)
            
            # Label
            centroid = coords.mean(axis=0).astype(int)
            cv2.putText(display_frame, zone_name, tuple(centroid),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(display_frame, f"Points: {len(current_points)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press 's' to save, 'r' to reset, 'q' to quit",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Zone Creator', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            if len(current_points) >= 3:
                zone_name = input("\nEnter zone name: ")
                color = [int(c) for c in input("Enter RGB color (e.g., 0 255 0): ").split()]
                
                zones[zone_name] = {
                    'coordinates': current_points.copy(),
                    'color': color
                }
                print(f"Zone '{zone_name}' saved with {len(current_points)} points")
                current_points = []
            else:
                print("Need at least 3 points to define a zone")
        
        elif key == ord('r'):
            current_points = []
            print("Points reset")
        
        elif key == ord('q'):
            break
    
    # Save to JSON
    output_path = 'data/zones/zone_config.json'
    with open(output_path, 'w') as f:
        json.dump(zones, f, indent=2)
    
    print(f"\nZones saved to {output_path}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Run zone creation tool
    create_zones_interactive(video_source=0)