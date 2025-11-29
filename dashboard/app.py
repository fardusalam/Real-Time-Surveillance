"""
Streamlit Dashboard for Office Activity Monitoring
Real-time visualization + Analytics + LLM Reports
"""

import streamlit as st
import cv2
import numpy as np
from datetime import datetime, date, timedelta
import pandas as pd
import sys
import os
import time

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analytics import AnalyticsEngine
from src.logger import ActivityLogger
from src.llm_reports import generate_report, save_report

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Office Activity Monitor",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .stButton>button {
        background-color: #667eea;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #764ba2;
    }
</style>
""", unsafe_allow_html=True)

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

# System status indicators
if os.path.exists('data/activity.db'):
    st.sidebar.success("Database Connected")
else:
    st.sidebar.error("Database Not Found")

# Display current time
st.sidebar.info(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ==================== PAGE 1: LIVE FEED ====================

if page == "📹 Live Feed":
    st.markdown('<p class="main-header">🎥 Live Monitoring</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Camera Feed")
        
        # Video placeholder
        video_placeholder = st.empty()
        
        # Control buttons
        button_col1, button_col2, button_col3 = st.columns(3)
        
        with button_col1:
            start_btn = st.button("▶️ Start Monitoring", use_container_width=True)
        
        with button_col2:
            stop_btn = st.button("⏸️ Stop Monitoring", use_container_width=True)
        
        with button_col3:
            snapshot_btn = st.button("📸 Take Snapshot", use_container_width=True)
        
        # Status message
        status_placeholder = st.empty()
        
        if start_btn:
            status_placeholder.info("🔄 Monitoring started... (Demo mode - implement video stream in main.py)")
        
        if stop_btn:
            status_placeholder.warning("⏸️ Monitoring stopped")
        
        if snapshot_btn:
            status_placeholder.success("📸 Snapshot saved to data/snapshots/")
        
        # Show placeholder frame
        placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder_img, "Live Feed - Connect main.py", (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        video_placeholder.image(placeholder_img, channels="BGR", use_container_width=True)
    
    with col2:
        st.subheader("📊 Real-Time Stats")
        
        # Fetch current stats from database
        try:
            logger = ActivityLogger()
            stats = logger.get_stats()
            
            st.metric("Total Persons Tracked", stats['total_persons'])
            st.metric("Total Events", stats['total_events'])
            st.metric("Posture Logs", stats['total_posture_logs'])
            
            st.markdown("---")
            
            st.subheader("🎯 Current Activity")
            
            # Get recent zone events (last 10)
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
            st.error(f"Error fetching stats: {e}")
    
    st.markdown("---")
    
    # Zone Status
    st.subheader("🗺️ Zone Status")
    
    try:
        analytics = AnalyticsEngine()
        zone_summary = analytics.get_zone_summary()
        
        if not zone_summary.empty:
            # Display zones in columns
            zone_cols = st.columns(len(zone_summary))
            
            for idx, (_, zone) in enumerate(zone_summary.iterrows()):
                with zone_cols[idx]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{zone['zone_name']}</div>
                        <div class="metric-value">{int(zone['total_entries'])}</div>
                        <div class="metric-label">entries today</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No zone data available for today")
    
    except Exception as e:
        st.error(f"Error loading zone data: {e}")

# ==================== PAGE 2: ANALYTICS ====================

elif page == "📊 Analytics":
    st.markdown('<p class="main-header">📊 Analytics Dashboard</p>', unsafe_allow_html=True)
    
    # Date selector
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        selected_date = st.date_input(
            "Select Date",
            value=date.today(),
            max_value=date.today()
        )
    
    with col2:
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()
    
    st.markdown("---")
    
    try:
        analytics = AnalyticsEngine()
        
        # ==================== KEY METRICS ====================
        
        st.subheader("📈 Key Metrics")
        
        data = analytics.get_daily_report_data(selected_date)
        
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("👥 Total Persons", data['total_unique_persons'])
        
        with metric_col2:
            st.metric("🚪 Total Entries", data['total_entries'])
        
        with metric_col3:
            st.metric("🏆 Most Active Zone", data['most_active_zone'])
        
        with metric_col4:
            peak_hour = data['peak_hours']['peak_hour']
            st.metric("⏰ Peak Hour", f"{peak_hour}:00" if peak_hour else "N/A")
        
        st.markdown("---")
        
        # ==================== ZONE ANALYSIS ====================
        
        st.subheader("🗺️ Zone Activity Analysis")
        
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            # Zone bar chart
            zone_fig = analytics.create_zone_bar_chart(selected_date)
            if zone_fig:
                st.plotly_chart(zone_fig, use_container_width=True)
            else:
                st.info("No zone data available")
        
        with chart_col2:
            # Zone heatmap
            heatmap_fig = analytics.create_zone_heatmap(selected_date)
            if heatmap_fig:
                st.plotly_chart(heatmap_fig, use_container_width=True)
            else:
                st.info("No heatmap data available")
        
        # Zone summary table
        with st.expander("📋 Detailed Zone Statistics"):
            zone_df = analytics.get_zone_summary(selected_date)
            if not zone_df.empty:
                st.dataframe(zone_df, use_container_width=True, hide_index=True)
            else:
                st.info("No data available")
        
        st.markdown("---")
        
        # ==================== POSTURE ANALYSIS ====================
        
        st.subheader("🧘 Posture Analysis")
        
        posture_col1, posture_col2 = st.columns(2)
        
        with posture_col1:
            # Posture pie chart
            posture_fig = analytics.create_posture_pie_chart(selected_date)
            if posture_fig:
                st.plotly_chart(posture_fig, use_container_width=True)
            else:
                st.info("No posture data available")
        
        with posture_col2:
            # Posture statistics
            posture_stats = analytics.get_overall_posture_stats(selected_date)
            if not posture_stats.empty:
                st.markdown("#### Summary")
                for _, row in posture_stats.iterrows():
                    st.markdown(f"""
                    - **{row['posture']}**: {row['total_minutes']:.1f} minutes ({row['percentage']:.1f}%)
                    """)
                
                # Health recommendation
                sitting = posture_stats[posture_stats['posture'] == 'SITTING']
                if not sitting.empty and sitting.iloc[0]['percentage'] > 70:
                    st.warning("⚠️ High sitting time detected (>70%). Encourage standing breaks!")
                elif not sitting.empty and sitting.iloc[0]['percentage'] < 30:
                    st.success("✅ Good balance of sitting and standing!")
            else:
                st.info("No posture data available")
        
        st.markdown("---")
        
        # ==================== TEMPORAL ANALYSIS ====================
        
        st.subheader("⏱️ Hourly Activity Pattern")
        
        hourly_fig = analytics.create_hourly_line_chart(selected_date)
        if hourly_fig:
            st.plotly_chart(hourly_fig, use_container_width=True)
        else:
            st.info("No hourly data available")
        
        # Peak hours analysis
        with st.expander("📊 Peak Hours Details"):
            peak_info = analytics.get_peak_hours(selected_date)
            if peak_info['peak_hour']:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Peak Hour", f"{peak_info['peak_hour']}:00")
                with col2:
                    st.metric("Entries", peak_info['peak_entries'])
                with col3:
                    st.metric("Unique Persons", peak_info['peak_persons'])
            else:
                st.info("No peak hour data")
        
        st.markdown("---")
        
        # ==================== PERSON ACTIVITY ====================
        
        st.subheader("👤 Individual Activity")
        
        person_df = analytics.get_person_activity_summary(selected_date)
        
        if not person_df.empty:
            st.dataframe(
                person_df.style.background_gradient(subset=['total_entries'], cmap='Blues'),
                use_container_width=True,
                hide_index=True
            )
            
            # Top 3 most active persons
            st.markdown("#### 🏆 Most Active Persons")
            top3_col1, top3_col2, top3_col3 = st.columns(3)
            
            for idx, (col, (_, person)) in enumerate(zip([top3_col1, top3_col2, top3_col3], person_df.head(3).iterrows())):
                with col:
                    medal = ["🥇", "🥈", "🥉"][idx]
                    st.markdown(f"""
                    {medal} **Person {person['person_id']}**
                    - Entries: {person['total_entries']}
                    - Zones: {person['zones_visited']}
                    - Active: {person['active_duration_minutes']:.1f} min
                    """)
        else:
            st.info("No person activity data available")
    
    except Exception as e:
        st.error(f"Error loading analytics: {e}")
        st.exception(e)

# ==================== PAGE 3: REPORTS ====================

elif page == "📝 Reports":
    st.markdown('<p class="main-header">📝 LLM-Generated Reports</p>', unsafe_allow_html=True)
    
    # Report generation section
    st.subheader("🤖 Generate New Report")
    
    gen_col1, gen_col2, gen_col3 = st.columns([2, 2, 1])
    
    with gen_col1:
        report_date = st.date_input(
            "Report Date",
            value=date.today(),
            max_value=date.today()
        )
    
    with gen_col2:
        report_method = st.selectbox(
            "Generation Method",
            ["template", "gemini", "ollama"],
            help="template: Rule-based (always works)\ngemini: Google AI (requires API key)\nollama: Local LLM (requires Ollama)"
        )
    
    with gen_col3:
        st.write("")  # Spacing
        st.write("")
        generate_btn = st.button("🚀 Generate Report", type="primary", use_container_width=True)
    
    # API key input for Gemini
    if report_method == "gemini":
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Get free API key from: https://makersuite.google.com/app/apikey"
        )
        if not api_key:
            api_key = os.getenv('GEMINI_API_KEY')
    else:
        api_key = None
    
    st.markdown("---")
    
    # Generate report
    if generate_btn:
        with st.spinner(f"Generating report using {report_method}... This may take 10-30 seconds."):
            try:
                if report_method == 'gemini' and not api_key:
                    st.error("Please provide Gemini API key or set GEMINI_API_KEY environment variable")
                else:
                    report_text = generate_report(
                        target_date=report_date,
                        method=report_method,
                        api_key=api_key
                    )
                    
                    if report_text:
                        # Save report
                        filename = save_report(report_text, report_date)
                        
                        st.success(f"✅ Report generated successfully! Saved to {filename}")
                        
                        # Display report
                        st.markdown("### 📄 Generated Report")
                        st.markdown(report_text)
                        
                        # Download button
                        st.download_button(
                            label="⬇️ Download Report",
                            data=report_text,
                            file_name=f"report_{report_date}.md",
                            mime="text/markdown"
                        )
                    else:
                        st.error("Report generation failed. Check logs for details.")
            
            except Exception as e:
                st.error(f"Error: {e}")
                st.exception(e)
    
    st.markdown("---")
    
    # ==================== PREVIOUS REPORTS ====================
    
    st.subheader("📚 Previous Reports")
    
    try:
        logger = ActivityLogger()
        reports = logger.get_all_reports(limit=30)
        
        if reports:
            # Create tabs for each report
            report_dates = [r[0] for r in reports]
            
            # Show reports in expandable sections
            for report_date, content, generated_at in reports:
                with st.expander(f"📅 {report_date} (Generated: {generated_at})"):
                    st.markdown(content)
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download",
                        data=content,
                        file_name=f"report_{report_date}.md",
                        mime="text/markdown",
                        key=f"download_{report_date}"
                    )
        else:
            st.info("No reports generated yet. Create your first report above!")
    
    except Exception as e:
        st.error(f"Error loading reports: {e}")

# ==================== PAGE 4: SETTINGS ====================

elif page == "⚙️ Settings":
    st.markdown('<p class="main-header">⚙️ System Settings</p>', unsafe_allow_html=True)
    
    # ==================== DATABASE MANAGEMENT ====================
    
    st.subheader("🗄️ Database Management")
    
    try:
        logger = ActivityLogger()
        stats = logger.get_stats()
        
        db_col1, db_col2, db_col3 = st.columns(3)
        
        with db_col1:
            st.metric("Database Size", f"{stats['db_size_mb']:.2f} MB")
        
        with db_col2:
            st.metric("Total Records", stats['total_events'] + stats['total_posture_logs'])
        
        with db_col3:
            st.metric("Reports Stored", stats['total_reports'])
        
        st.markdown("---")
        
        # Database actions
        action_col1, action_col2, action_col3 = st.columns(3)
        
        with action_col1:
            if st.button("💾 Backup Database", use_container_width=True):
                try:
                    logger.backup_database()
                    st.success("✅ Database backed up successfully!")
                except Exception as e:
                    st.error(f"Backup failed: {e}")
        
        with action_col2:
            cleanup_days = st.number_input("Days to keep", min_value=7, max_value=365, value=30)
            if st.button("🧹 Cleanup Old Data", use_container_width=True):
                if st.checkbox("Confirm cleanup"):
                    try:
                        logger.cleanup_old_data(days=cleanup_days)
                        st.success(f"✅ Deleted data older than {cleanup_days} days")
                    except Exception as e:
                        st.error(f"Cleanup failed: {e}")
        
        with action_col3:
            if st.button("📊 View DB Stats", use_container_width=True):
                st.json(stats)
    
    except Exception as e:
        st.error(f"Error accessing database: {e}")
    
    st.markdown("---")
    
    # ==================== ZONE CONFIGURATION ====================
    
    st.subheader("🗺️ Zone Configuration")
    
    zone_file = "data/zones/zone_config.json"
    
    if os.path.exists(zone_file):
        import json
        with open(zone_file, 'r') as f:
            zones = json.load(f)
        
        st.success(f"✅ {len(zones)} zones configured")
        
        for zone_name, zone_data in zones.items():
            with st.expander(f"Zone: {zone_name}"):
                st.write(f"**Color:** RGB{tuple(zone_data['color'])}")
                st.write(f"**Points:** {len(zone_data['coordinates'])}")
                st.json(zone_data)
    else:
        st.warning("⚠️ No zones configured yet")
        st.info("Run: `python src/zones.py` to create zones interactively")
    
    if st.button("🎨 Create New Zones", use_container_width=True):
        st.info("Run in terminal: `python src/zones.py`")
    
    st.markdown("---")
    
    # ==================== SYSTEM INFO ====================
    
    st.subheader("💻 System Information")
    
    import torch
    
    sys_col1, sys_col2 = st.columns(2)
    
    with sys_col1:
        st.markdown("""
        **Python Version:** {}
        
        **GPU Available:** {}
        
        **CUDA Version:** {}
        
        **PyTorch Version:** {}
        """.format(
            sys.version.split()[0],
            "✅ Yes" if torch.cuda.is_available() else "❌ No",
            torch.version.cuda if torch.cuda.is_available() else "N/A",
            torch.__version__
        ))
    
    with sys_col2:
        if torch.cuda.is_available():
            st.markdown(f"""
            **GPU Model:** {torch.cuda.get_device_name(0)}
            
            **GPU Memory:** {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB
            
            **CUDA Devices:** {torch.cuda.device_count()}
            """)
        else:
            st.warning("GPU not detected. System will use CPU (slower)")
    
    st.markdown("---")
    
    # ==================== ABOUT ====================
    
    st.subheader("ℹ️ About")
    
    st.markdown("""
    ### Office Activity Monitoring System
    
    **Version:** 1.0.0
    
    **Features:**
    - Real-time person detection and tracking
    - Multi-zone monitoring
    - Posture estimation (Sitting/Standing)
    - Advanced analytics and visualizations
    - LLM-powered report generation
    
    **Technologies:**
    - YOLOv8 (Detection)
    - ByteTrack (Tracking)
    - MediaPipe (Pose Estimation)
    - Streamlit (Dashboard)
    - Google Gemini / Ollama (LLM)
    
    **Developed for:** Final Year Project
    
    ---
    
    📧 Support: Check documentation in `/docs`
    """)

# ==================== FOOTER ====================

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center; color: #888; font-size: 0.8rem;'>
    <p>Office Activity Monitor v1.0</p>
    <p>© 2025 Final Year Project</p>
</div>
""", unsafe_allow_html=True)
