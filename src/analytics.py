"""
Analytics Engine for Office Activity Monitoring
Processes database logs and generates insights
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class AnalyticsEngine:
    def __init__(self, db_path='data/activity.db'):
        self.db_path = db_path
    
    def _get_connection(self):
        """Create database connection"""
        return sqlite3.connect(self.db_path)
    
    # ==================== ZONE ANALYTICS ====================
    
    def get_zone_summary(self, target_date=None):
        """
        Get zone activity summary for a specific date
        Returns: DataFrame with entries, exits, avg duration per zone
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        WITH entry_exit_pairs AS (
            SELECT 
                person_id,
                zone_name,
                timestamp as entry_time,
                LEAD(timestamp) OVER (PARTITION BY person_id, zone_name ORDER BY timestamp) as exit_time,
                event_type
            FROM zone_events
            WHERE DATE(timestamp) = ?
        )
        SELECT 
            zone_name,
            COUNT(CASE WHEN event_type = 'ENTER' THEN 1 END) as total_entries,
            COUNT(CASE WHEN event_type = 'EXIT' THEN 1 END) as total_exits,
            AVG(CASE 
                WHEN exit_time IS NOT NULL 
                THEN (julianday(exit_time) - julianday(entry_time)) * 24 * 60 
            END) as avg_duration_minutes,
            MAX(CASE 
                WHEN exit_time IS NOT NULL 
                THEN (julianday(exit_time) - julianday(entry_time)) * 24 * 60 
            END) as max_duration_minutes
        FROM entry_exit_pairs
        WHERE event_type = 'ENTER'
        GROUP BY zone_name
        ORDER BY total_entries DESC
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        # Fill NaN with 0
        df = df.fillna(0)
        
        return df
    
    def get_zone_occupancy_timeline(self, target_date=None, interval_minutes=15):
        """
        Get zone occupancy over time (time series)
        Returns: DataFrame with timestamp, zone, occupancy count
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            strftime('%Y-%m-%d %H:%M', timestamp) as time_slot,
            zone_name,
            COUNT(DISTINCT person_id) as occupancy
        FROM zone_events
        WHERE DATE(timestamp) = ? AND event_type = 'ENTER'
        GROUP BY time_slot, zone_name
        ORDER BY time_slot
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    def get_zone_heatmap_data(self, target_date=None):
        """
        Get hourly zone activity heatmap data
        Returns: DataFrame with hour, zone_name, entries
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            CAST(strftime('%H', timestamp) AS INTEGER) as hour,
            zone_name,
            COUNT(*) as entries
        FROM zone_events
        WHERE DATE(timestamp) = ? AND event_type = 'ENTER'
        GROUP BY hour, zone_name
        ORDER BY hour, zone_name
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    # ==================== POSTURE ANALYTICS ====================
    
    def get_posture_distribution(self, target_date=None):
        """
        Get sitting vs standing time per person
        Returns: DataFrame with person_id, posture, total_minutes
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            person_id,
            posture,
            COUNT(*) as observations,
            COUNT(*) * 10.0 / 60.0 as estimated_minutes
        FROM posture_logs
        WHERE DATE(timestamp) = ? AND posture != 'UNKNOWN'
        GROUP BY person_id, posture
        ORDER BY person_id, posture
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    def get_overall_posture_stats(self, target_date=None):
        """
        Get overall sitting vs standing statistics
        Returns: DataFrame with posture, total_time, percentage
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            posture,
            COUNT(*) as observations,
            COUNT(*) * 10.0 / 60.0 as total_minutes,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
        FROM posture_logs
        WHERE DATE(timestamp) = ? AND posture != 'UNKNOWN'
        GROUP BY posture
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    def get_posture_timeline(self, person_id, target_date=None):
        """
        Get posture changes over time for a specific person
        Returns: DataFrame with timestamp, posture
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            timestamp,
            posture,
            zone_name
        FROM posture_logs
        WHERE person_id = ? AND DATE(timestamp) = ?
        ORDER BY timestamp
        """
        
        df = pd.read_sql_query(query, conn, params=(person_id, target_date))
        conn.close()
        
        return df
    
    # ==================== PERSON ANALYTICS ====================
    
    def get_person_activity_summary(self, target_date=None):
        """
        Get activity summary per person
        Returns: DataFrame with person_id, zones_visited, total_entries, active_time
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            person_id,
            COUNT(DISTINCT zone_name) as zones_visited,
            COUNT(*) as total_entries,
            MIN(timestamp) as first_seen,
            MAX(timestamp) as last_seen,
            ROUND((julianday(MAX(timestamp)) - julianday(MIN(timestamp))) * 24 * 60, 2) as active_duration_minutes
        FROM zone_events
        WHERE DATE(timestamp) = ? AND event_type = 'ENTER'
        GROUP BY person_id
        ORDER BY total_entries DESC
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    def get_most_active_persons(self, target_date=None, limit=10):
        """
        Get top N most active persons
        Returns: DataFrame sorted by activity
        """
        df = self.get_person_activity_summary(target_date)
        return df.head(limit)
    
    # ==================== TEMPORAL ANALYTICS ====================
    
    def get_hourly_activity(self, target_date=None):
        """
        Get activity breakdown by hour
        Returns: DataFrame with hour, total_entries, unique_persons
        """
        if target_date is None:
            target_date = date.today()
        
        conn = self._get_connection()
        
        query = """
        SELECT 
            CAST(strftime('%H', timestamp) AS INTEGER) as hour,
            COUNT(*) as total_entries,
            COUNT(DISTINCT person_id) as unique_persons
        FROM zone_events
        WHERE DATE(timestamp) = ? AND event_type = 'ENTER'
        GROUP BY hour
        ORDER BY hour
        """
        
        df = pd.read_sql_query(query, conn, params=(target_date,))
        conn.close()
        
        return df
    
    def get_peak_hours(self, target_date=None):
        """
        Identify peak activity hours
        Returns: dict with peak_hour, peak_entries
        """
        df = self.get_hourly_activity(target_date)
        
        if df.empty:
            return {'peak_hour': None, 'peak_entries': 0}
        
        peak_row = df.loc[df['total_entries'].idxmax()]
        
        return {
            'peak_hour': int(peak_row['hour']),
            'peak_entries': int(peak_row['total_entries']),
            'peak_persons': int(peak_row['unique_persons'])
        }
    
    # ==================== WEEKLY/MONTHLY TRENDS ====================
    
    def get_weekly_trend(self, weeks=4):
        """
        Get activity trend over past N weeks
        Returns: DataFrame with week, total_entries, avg_daily_entries
        """
        conn = self._get_connection()
        end_date = date.today()
        start_date = end_date - timedelta(weeks=weeks)
        
        query = """
        SELECT 
            strftime('%Y-W%W', timestamp) as week,
            DATE(timestamp) as date,
            COUNT(*) as entries
        FROM zone_events
        WHERE DATE(timestamp) >= ? AND event_type = 'ENTER'
        GROUP BY date
        ORDER BY date
        """
        
        df = pd.read_sql_query(query, conn, params=(start_date,))
        conn.close()
        
        if df.empty:
            return df
        
        # Aggregate by week
        weekly = df.groupby('week').agg({
            'entries': ['sum', 'mean', 'count']
        }).reset_index()
        
        weekly.columns = ['week', 'total_entries', 'avg_daily_entries', 'days_recorded']
        
        return weekly
    
    # ==================== COMPREHENSIVE DAILY REPORT DATA ====================
    
    def get_daily_report_data(self, target_date=None):
        """
        Get all data needed for LLM report generation
        Returns: dict with all key metrics
        """
        if target_date is None:
            target_date = date.today()
        
        data = {
            'date': str(target_date),
            'zone_summary': self.get_zone_summary(target_date).to_dict('records'),
            'posture_stats': self.get_overall_posture_stats(target_date).to_dict('records'),
            'person_summary': self.get_person_activity_summary(target_date).to_dict('records'),
            'hourly_activity': self.get_hourly_activity(target_date).to_dict('records'),
            'peak_hours': self.get_peak_hours(target_date),
        }
        
        # Add summary statistics
        conn = self._get_connection()
        
        # Total unique persons
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(DISTINCT person_id) 
            FROM zone_events 
            WHERE DATE(timestamp) = ?
        """, (target_date,))
        
        data['total_unique_persons'] = cursor.fetchone()[0]
        
        # Total entries
        cursor.execute("""
            SELECT COUNT(*) 
            FROM zone_events 
            WHERE DATE(timestamp) = ? AND event_type = 'ENTER'
        """, (target_date,))
        
        data['total_entries'] = cursor.fetchone()[0]
        
        # Most active zone
        if data['zone_summary']:
            data['most_active_zone'] = max(data['zone_summary'], 
                                          key=lambda x: x['total_entries'])['zone_name']
        else:
            data['most_active_zone'] = 'None'
        
        conn.close()
        
        return data
    
    # ==================== VISUALIZATION HELPERS ====================
    
    def create_zone_bar_chart(self, target_date=None):
        """Create zone activity bar chart"""
        df = self.get_zone_summary(target_date)
        
        if df.empty:
            return None
        
        fig = px.bar(df, 
                     x='zone_name', 
                     y='total_entries',
                     title=f'Zone Activity - {target_date or date.today()}',
                     labels={'zone_name': 'Zone', 'total_entries': 'Total Entries'},
                     color='total_entries',
                     color_continuous_scale='Blues')
        
        fig.update_layout(showlegend=False)
        
        return fig
    
    def create_posture_pie_chart(self, target_date=None):
        """Create posture distribution pie chart"""
        df = self.get_overall_posture_stats(target_date)
        
        if df.empty:
            return None
        
        fig = px.pie(df, 
                     values='total_minutes', 
                     names='posture',
                     title=f'Sitting vs Standing Time - {target_date or date.today()}',
                     color_discrete_sequence=['#FF6B6B', '#4ECDC4'])
        
        return fig
    
    def create_hourly_line_chart(self, target_date=None):
        """Create hourly activity line chart"""
        df = self.get_hourly_activity(target_date)
        
        if df.empty:
            return None
        
        fig = px.line(df, 
                      x='hour', 
                      y='total_entries',
                      title=f'Hourly Activity Pattern - {target_date or date.today()}',
                      labels={'hour': 'Hour of Day', 'total_entries': 'Total Entries'},
                      markers=True)
        
        fig.update_traces(line_color='#667eea', line_width=3)
        fig.update_xaxis(tickmode='linear', dtick=1)
        
        return fig
    
    def create_zone_heatmap(self, target_date=None):
        """Create zone activity heatmap"""
        df = self.get_zone_heatmap_data(target_date)
        
        if df.empty:
            return None
        
        # Pivot for heatmap
        pivot_df = df.pivot(index='zone_name', columns='hour', values='entries')
        pivot_df = pivot_df.fillna(0)
        
        fig = px.imshow(pivot_df,
                        labels=dict(x="Hour of Day", y="Zone", color="Entries"),
                        title=f'Zone Activity Heatmap - {target_date or date.today()}',
                        color_continuous_scale='YlOrRd',
                        aspect='auto')
        
        return fig


# ==================== TESTING ====================

if __name__ == '__main__':
    # Test analytics engine
    analytics = AnalyticsEngine()
    
    print("=== Testing Analytics Engine ===\n")
    
    # Test zone summary
    print("1. Zone Summary:")
    zone_df = analytics.get_zone_summary()
    print(zone_df)
    print()
    
    # Test posture stats
    print("2. Posture Statistics:")
    posture_df = analytics.get_overall_posture_stats()
    print(posture_df)
    print()
    
    # Test person activity
    print("3. Person Activity Summary:")
    person_df = analytics.get_person_activity_summary()
    print(person_df)
    print()
    
    # Test peak hours
    print("4. Peak Hours:")
    peak = analytics.get_peak_hours()
    print(peak)
    print()
    
    # Test daily report data
    print("5. Daily Report Data:")
    report_data = analytics.get_daily_report_data()
    print(f"Total Persons: {report_data['total_unique_persons']}")
    print(f"Total Entries: {report_data['total_entries']}")
    print(f"Most Active Zone: {report_data['most_active_zone']}")
