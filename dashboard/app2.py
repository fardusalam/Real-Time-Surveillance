"""
Modified Dashboard with Live Video Integration
This version shows live camera feed inside the dashboard
"""

import streamlit as st
import cv2
import numpy as np
from datetime import datetime, date
import pandas as pd
import sys
import os
import time
import threading

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detection import PersonDetector
from src.tracking import PersonTracker
from src.pose import PoseEstimator, PoseCache
from src.zones import ZoneMonitor
from src.logger import ActivityLogger
from src.analytics import AnalyticsEngine
from src.llm_reports import generate_report, save_report

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Office Activity Monitor",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== INITIALIZE SESSION STATE ====================

if 'monitoring_active' not in st.session_state:
    st.session_state.monitoring_active = False

if 'video_processor' not in st.session_state:
    st.session_state.video_processor = None

# ==================== VIDEO PROCESSOR CLASS ====================

class VideoProcessor:
    """Process video in background thread"""
    
    def __init__(self):
        self.detector = PersonDetector()
        self.tracker = PersonTracker()
        self.pose_estimator = PoseEstimator()
        self.zone_monitor = ZoneMonitor()
        self.logger = ActivityLogger()
        self.pose_cache = PoseCache()
        
        self.frame = None
        self.running = False
        self.frame_count = 0
        
        self.zone_monitor.register_callback(self.on_zone_event)
    
    def on_zone_event(self, event):
        """Log zone events"""
        self.logger.log_zone_event(
            event['person_id'],
            event['zone'],
            event['type'],
            event.get('duration')
        )
    
    def start(self, source=0):
        """Start video processing"""
        self.running = True
        self.thread = threading.Thread(target=self._process_video, args=(source,))
        self.thread.daemon = True
        self.thread.start()
    
    def _process_video(self, source):
        """Video processing loop"""
        cap = cv2.VideoCapture(source)
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect persons
            boxes, confidences = self.detector.detect(frame)
            
            # Track persons
            detections_sv = self.tracker.update(boxes, confidences)
            persons = self.tracker.get_tracked_persons(detections_sv)
            
            # Process each person
            for person in persons:
                person_id = person['id']
                bbox = person['bbox']
                center = person['center']
                
                # Check zones
                current_zone = self.zone_monitor.check_zones(person_id, center)
                
                # Estimate posture (every 10 frames)
                posture = self.pose_cache.get(person_id, self.frame_count)
                if posture is None:
                    posture = self.pose_estimator.estimate_posture(frame, bbox)
                    self.pose_cache.set(person_id, posture, self.frame_count)
                    
                    if current_zone:
                        self.logger.log_posture(person_id, current_zone, posture)
                
                # Draw person
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 255, 0) if posture == 'STANDING' else (0, 100, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"ID:{person_id} | {posture}"
                if current_zone:
                    label += f" | {current_zone}"
                
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw zones
            self.zone_monitor.draw_zones(frame)
            
            # Add info
            cv2.putText(frame, f"Frame: {self.frame_count} | Persons: {len(persons)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            self.frame = frame
            self.frame_count += 1
        
        cap.release()
    
    def get_frame(self):
        """Get current frame"""
        return self.frame
    
    def stop(self):
        """Stop processing"""
        self.running = False

# ==================== SIDEBAR ====================

st.sidebar.title("🏢 Office Monitor")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📹 Live Feed", "📊 Analytics", "📝 Reports", "⚙️ Settings"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")

if os.path.exists('data/activity.db'):
    st.sidebar.success("✅ Database Connected")
else:
    st.sidebar.error("❌ Database Not Found")

st.sidebar.info(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ==================== PAGE 1: LIVE FEED WITH REAL VIDEO ====================

if page == "📹 Live Feed":
    st.markdown('<p style="font-size:2.5rem; font-weight:bold; color:#1f77b4; text-align:center;">🎥 Live Monitoring</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Camera Feed")
        
        # Video placeholder
        video_placeholder = st.empty()
        
        # Control buttons
        button_col1, button_col2 = st.columns(2)
        
        with button_col1:
            if st.button("▶️ Start Monitoring", disabled=st.session_state.monitoring_active, use_container_width=True):
                # Start video processor
                if st.session_state.video_processor is None:
                    st.session_state.video_processor = VideoProcessor()
                
                st.session_state.video_processor.start(source=0)
                st.session_state.monitoring_active = True
                st.rerun()
        
        with button_col2:
            if st.button("⏸️ Stop Monitoring", disabled=not st.session_state.monitoring_active, use_container_width=True):
                if st.session_state.video_processor:
                    st.session_state.video_processor.stop()
                st.session_state.monitoring_active = False
                st.rerun()
        
        # Display video
        if st.session_state.monitoring_active and st.session_state.video_processor:
            # Continuous frame update
            while st.session_state.monitoring_active:
                frame = st.session_state.video_processor.get_frame()
                
                if frame is not None:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                
                time.sleep(0.03)  # ~30 FPS
        else:
            # Show placeholder
            placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder_img, "Click 'Start Monitoring' to begin", (100, 240),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            video_placeholder.image(placeholder_img, channels="BGR", use_container_width=True)
    
    with col2:
        st.subheader("📊 Real-Time Stats")
        
        # Fetch current stats
        try:
            logger = ActivityLogger()
            stats = logger.get_stats()
            
            st.metric("Total Persons Tracked", stats['total_persons'])
            st.metric("Total Events", stats['total_events'])
            st.metric("Posture Logs", stats['total_posture_logs'])
            
            st.markdown("---")
            
            st.subheader("🎯 Current Activity")
            
            # Recent events
            import sqlite3
            conn = sqlite3.connect('data/activity.db')
            recent_df = pd.read_sql_query("""
                SELECT 
                    strftime('%H:%M:%S', timestamp) as time,
                    person_id,
                    zone_name,
                    event_type
                FROM zone_events
                ORDER BY timestamp DESC
                LIMIT 10
            """, conn)
            conn.close()
            
            if not recent_df.empty:
                st.dataframe(recent_df, use_container_width=True, hide_index=True)
            else:
                st.info("No recent activity")
        
        except Exception as e:
            st.error(f"Error: {e}")

# ==================== OTHER PAGES (Keep as before) ====================

elif page == "📊 Analytics":
    st.markdown('<p style="font-size:2.5rem; font-weight:bold; color:#1f77b4; text-align:center;">📊 Analytics Dashboard</p>', unsafe_allow_html=True)
    st.info("Analytics page - same as before (use previous dashboard code)")

elif page == "📝 Reports":
    st.markdown('<p style="font-size:2.5rem; font-weight:bold; color:#1f77b4; text-align:center;">📝 Reports</p>', unsafe_allow_html=True)
    st.info("Reports page - same as before (use previous dashboard code)")

elif page == "⚙️ Settings":
    st.markdown('<p style="font-size:2.5rem; font-weight:bold; color:#1f77b4; text-align:center;">⚙️ Settings</p>', unsafe_allow_html=True)
    st.info("Settings page - same as before (use previous dashboard code)")