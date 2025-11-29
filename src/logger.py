# src/logger.py
import sqlite3
from datetime import datetime, timedelta
import os
import shutil

class ActivityLogger:
    def __init__(self, db_path='data/activity.db'):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.create_tables()
    
    def create_tables(self):
        """Create all necessary tables"""
        cursor = self.conn.cursor()
        
        # Persons table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS persons (
                person_id INTEGER PRIMARY KEY,
                first_seen TIMESTAMP,
                last_seen TIMESTAMP
            )
        ''')
        
        # Zone events table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS zone_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP,
                person_id INTEGER,
                zone_name TEXT,
                event_type TEXT,
                duration_seconds REAL,
                FOREIGN KEY (person_id) REFERENCES persons(person_id)
            )
        ''')
        
        # Posture logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS posture_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP,
                person_id INTEGER,
                zone_name TEXT,
                posture TEXT,
                confidence REAL,
                FOREIGN KEY (person_id) REFERENCES persons(person_id)
            )
        ''')
        
        # Daily reports table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_date DATE UNIQUE,
                content TEXT,
                generated_at TIMESTAMP
            )
        ''')
        
        # Create indices for faster queries
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_zone_events_timestamp ON zone_events(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_posture_timestamp ON posture_logs(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_zone_events_person ON zone_events(person_id)')
        
        self.conn.commit()
    
    def log_person(self, person_id):
        """Register new person or update last_seen"""
        cursor = self.conn.cursor()
        now = datetime.now()
        
        cursor.execute('''
            INSERT INTO persons (person_id, first_seen, last_seen)
            VALUES (?, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET last_seen=?
        ''', (person_id, now, now, now))
        
        self.conn.commit()
    
    def log_zone_event(self, person_id, zone_name, event_type, duration=None):
        """Log zone entry/exit event"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT INTO zone_events (timestamp, person_id, zone_name, event_type, duration_seconds)
            VALUES (?, ?, ?, ?, ?)
        ''', (datetime.now(), person_id, zone_name, event_type, duration))
        
        self.conn.commit()
        
        print(f"[LOG] Person {person_id} {event_type} {zone_name}" + 
              (f" (duration: {duration:.1f}s)" if duration else ""))
    
    def log_posture(self, person_id, zone_name, posture, confidence=1.0):
        """Log posture observation"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT INTO posture_logs (timestamp, person_id, zone_name, posture, confidence)
            VALUES (?, ?, ?, ?, ?)
        ''', (datetime.now(), person_id, zone_name, posture, confidence))
        
        self.conn.commit()
    
    def save_report(self, report_date, content):
        """Save generated report"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO reports (report_date, content, generated_at)
            VALUES (?, ?, ?)
        ''', (report_date, content, datetime.now()))
        
        self.conn.commit()
    
    def get_report(self, report_date):
        """Retrieve saved report"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            SELECT content, generated_at FROM reports
            WHERE report_date = ?
        ''', (report_date,))
        
        result = cursor.fetchone()
        return result if result else None
    
    def get_all_reports(self, limit=30):
        """Get recent reports"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            SELECT report_date, content, generated_at FROM reports
            ORDER BY report_date DESC
            LIMIT ?
        ''', (limit,))
        
        return cursor.fetchall()
    
    def backup_database(self, backup_dir='data/backups'):
        """Create database backup"""
        os.makedirs(backup_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = os.path.join(backup_dir, f'activity_backup_{timestamp}.db')
        
        shutil.copy2(self.db_path, backup_path)
        print(f"[BACKUP] Database backed up to {backup_path}")
        
        # Clean old backups (keep last 7)
        backups = sorted([f for f in os.listdir(backup_dir) if f.endswith('.db')])
        if len(backups) > 7:
            for old_backup in backups[:-7]:
                os.remove(os.path.join(backup_dir, old_backup))
    
    def cleanup_old_data(self, days=30):
        """Remove data older than specified days"""
        cursor = self.conn.cursor()
        cutoff_date = datetime.now() - timedelta(days=days)
        
        # Delete old events
        cursor.execute('DELETE FROM zone_events WHERE timestamp < ?', (cutoff_date,))
        cursor.execute('DELETE FROM posture_logs WHERE timestamp < ?', (cutoff_date,))
        
        deleted_events = cursor.rowcount
        self.conn.commit()
        
        # Vacuum database to reclaim space
        cursor.execute('VACUUM')
        
        print(f"[CLEANUP] Removed {deleted_events} records older than {days} days")
    
    def get_stats(self):
        """Get database statistics"""
        cursor = self.conn.cursor()
        
        stats = {}
        
        cursor.execute('SELECT COUNT(*) FROM persons')
        stats['total_persons'] = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM zone_events')
        stats['total_events'] = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM posture_logs')
        stats['total_posture_logs'] = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM reports')
        stats['total_reports'] = cursor.fetchone()[0]
        
        # Database size
        stats['db_size_mb'] = os.path.getsize(self.db_path) / (1024 * 1024)
        
        return stats
    
    def close(self):
        """Close database connection"""
        self.conn.close()
    
    def __del__(self):
        self.close()