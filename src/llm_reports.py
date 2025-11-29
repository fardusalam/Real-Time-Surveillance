"""
LLM Report Generation Module
Generates natural language reports from analytics data
Supports: Google Gemini API (free) and Local Ollama
"""

import os
import json
from datetime import date, datetime
from src.analytics import AnalyticsEngine

# ==================== GOOGLE GEMINI (FREE API) ====================

def generate_report_gemini(target_date=None, api_key=None):
    """
    Generate report using Google Gemini API (Free tier: 60 requests/min)
    Get API key from: https://makersuite.google.com/app/apikey
    """
    try:
        import google.generativeai as genai
    except ImportError:
        print("Error: google-generativeai not installed")
        print("Install with: pip install google-generativeai")
        return None
    
    if target_date is None:
        target_date = date.today()
    
    # Get API key
    if api_key is None:
        api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key:
        print("Error: GEMINI_API_KEY not found")
        print("Set it with: export GEMINI_API_KEY='your_key_here'")
        return None
    
    # Configure Gemini
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-pro')
    
    # Fetch analytics data
    analytics = AnalyticsEngine()
    data = analytics.get_daily_report_data(target_date)
    
    # Create comprehensive prompt
    prompt = f"""You are an office activity analyst. Generate a professional daily activity report based on the following data:

**Date:** {data['date']}

**Overall Statistics:**
- Total Unique Persons Detected: {data['total_unique_persons']}
- Total Zone Entries: {data['total_entries']}
- Most Active Zone: {data['most_active_zone']}
- Peak Activity Hour: {data['peak_hours']['peak_hour']}:00 with {data['peak_hours']['peak_entries']} entries

**Zone Activity Details:**
{json.dumps(data['zone_summary'], indent=2)}

**Posture Analysis:**
{json.dumps(data['posture_stats'], indent=2)}

**Hourly Activity Pattern:**
{json.dumps(data['hourly_activity'], indent=2)}

**Person Activity Summary (Top 5):**
{json.dumps(data['person_summary'][:5], indent=2)}

Please provide a well-structured report with the following sections:

1. **Executive Summary** (2-3 sentences summarizing key findings)

2. **Activity Overview** (Overall office activity for the day)

3. **Zone Analysis** (Which zones were most/least active, average durations)

4. **Posture Insights** (Sitting vs standing patterns, health considerations)

5. **Peak Hours** (When was the office busiest/quietest)

6. **Key Observations** (3-4 bullet points of interesting patterns)

7. **Recommendations** (If any concerning patterns detected, suggest improvements)

Format the report professionally with clear section headers. Keep it concise and actionable.
"""
    
    try:
        # Generate report
        response = model.generate_content(prompt)
        report_text = response.text
        
        return report_text
    
    except Exception as e:
        print(f"Error generating Gemini report: {e}")
        return None


# ==================== LOCAL OLLAMA (OFFLINE) ====================

def generate_report_ollama(target_date=None, model='llama3'):
    """
    Generate report using local Ollama
    Install: curl -fsSL https://ollama.com/install.sh | sh
    Download model: ollama pull llama3
    """
    try:
        import requests
    except ImportError:
        print("Error: requests not installed")
        print("Install with: pip install requests")
        return None
    
    if target_date is None:
        target_date = date.today()
    
    # Fetch analytics data
    analytics = AnalyticsEngine()
    data = analytics.get_daily_report_data(target_date)
    
    # Create prompt (same as Gemini)
    prompt = f"""You are an office activity analyst. Generate a professional daily activity report.

Date: {data['date']}

Overall Statistics:
- Total Persons: {data['total_unique_persons']}
- Total Entries: {data['total_entries']}
- Most Active Zone: {data['most_active_zone']}
- Peak Hour: {data['peak_hours']['peak_hour']}:00 with {data['peak_hours']['peak_entries']} entries

Zone Summary: {json.dumps(data['zone_summary'], indent=2)}
Posture Stats: {json.dumps(data['posture_stats'], indent=2)}

Provide:
1. Executive Summary (2-3 sentences)
2. Activity Overview
3. Zone Analysis
4. Posture Insights
5. Key Observations (3-4 bullet points)
6. Recommendations

Keep it professional and concise.
"""
    
    try:
        # Call Ollama API
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model,
                'prompt': prompt,
                'stream': False
            },
            timeout=60
        )
        
        if response.status_code == 200:
            report_text = response.json()['response']
            return report_text
        else:
            print(f"Ollama error: {response.status_code}")
            return None
    
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to Ollama. Is it running?")
        print("Start with: ollama serve")
        return None
    except Exception as e:
        print(f"Error generating Ollama report: {e}")
        return None


# ==================== FALLBACK: TEMPLATE-BASED REPORT ====================

def generate_template_report(target_date=None):
    """
    Fallback: Generate simple template-based report (no LLM needed)
    Useful for testing or when LLM is unavailable
    """
    if target_date is None:
        target_date = date.today()
    
    analytics = AnalyticsEngine()
    data = analytics.get_daily_report_data(target_date)
    
    # Build report using templates
    report = f"""
# Office Activity Report - {data['date']}

## Executive Summary

On {data['date']}, the office recorded **{data['total_entries']} total entries** from **{data['total_unique_persons']} unique individuals**. The most active zone was **{data['most_active_zone']}**, with peak activity occurring at **{data['peak_hours']['peak_hour']}:00** ({data['peak_hours']['peak_entries']} entries).

---

## Activity Overview

### Zone Performance
"""
    
    if data['zone_summary']:
        report += "\n| Zone | Entries | Avg Duration (min) |\n"
        report += "|------|---------|--------------------|\n"
        for zone in data['zone_summary']:
            report += f"| {zone['zone_name']} | {zone['total_entries']} | {zone['avg_duration_minutes']:.1f} |\n"
    else:
        report += "\nNo zone activity recorded.\n"
    
    report += "\n### Posture Analysis\n\n"
    
    if data['posture_stats']:
        for posture in data['posture_stats']:
            report += f"- **{posture['posture']}**: {posture['total_minutes']:.1f} minutes ({posture['percentage']}%)\n"
    else:
        report += "No posture data available.\n"
    
    report += "\n---\n\n## Hourly Activity Pattern\n\n"
    
    if data['hourly_activity']:
        report += "| Hour | Entries | Unique Persons |\n"
        report += "|------|---------|----------------|\n"
        for hour_data in data['hourly_activity']:
            report += f"| {hour_data['hour']:02d}:00 | {hour_data['total_entries']} | {hour_data['unique_persons']} |\n"
    else:
        report += "No hourly data available.\n"
    
    report += "\n---\n\n## Key Observations\n\n"
    
    # Generate simple observations
    observations = []
    
    if data['peak_hours']['peak_hour']:
        observations.append(f"Peak activity occurred at {data['peak_hours']['peak_hour']}:00")
    
    if data['zone_summary']:
        most_active = max(data['zone_summary'], key=lambda x: x['total_entries'])
        observations.append(f"{most_active['zone_name']} was the busiest zone with {most_active['total_entries']} entries")
    
    if data['posture_stats']:
        sitting = next((p for p in data['posture_stats'] if p['posture'] == 'SITTING'), None)
        standing = next((p for p in data['posture_stats'] if p['posture'] == 'STANDING'), None)
        
        if sitting and standing:
            if sitting['total_minutes'] > standing['total_minutes']:
                observations.append(f"Employees spent more time sitting ({sitting['percentage']:.1f}%) than standing")
            else:
                observations.append(f"Employees spent more time standing ({standing['percentage']:.1f}%) than sitting")
    
    if data['total_unique_persons'] < 5:
        observations.append("Low office occupancy detected")
    
    for i, obs in enumerate(observations, 1):
        report += f"{i}. {obs}\n"
    
    report += "\n---\n\n## Recommendations\n\n"
    
    # Simple rule-based recommendations
    if data['posture_stats']:
        sitting = next((p for p in data['posture_stats'] if p['posture'] == 'SITTING'), None)
        if sitting and sitting['percentage'] > 70:
            report += "- **Health Alert**: High sitting time detected (>70%). Encourage standing breaks or walking meetings.\n"
    
    if data['zone_summary']:
        for zone in data['zone_summary']:
            if zone['avg_duration_minutes'] > 60:
                report += f"- Zone **{zone['zone_name']}** shows extended durations (avg {zone['avg_duration_minutes']:.1f} min). Consider reviewing space efficiency.\n"
    
    report += "\n---\n\n*Report generated automatically at {}*\n".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    return report


# ==================== UNIFIED REPORT GENERATOR ====================

def generate_report(target_date=None, method='gemini', api_key=None):
    """
    Unified report generator
    
    Args:
        target_date: Date to generate report for (default: today)
        method: 'gemini', 'ollama', or 'template'
        api_key: API key for Gemini (if using)
    
    Returns:
        Report text (string)
    """
    print(f"Generating report for {target_date or date.today()} using {method}...")
    
    if method == 'gemini':
        report = generate_report_gemini(target_date, api_key)
    elif method == 'ollama':
        report = generate_report_ollama(target_date)
    elif method == 'template':
        report = generate_template_report(target_date)
    else:
        print(f"Unknown method: {method}. Using template.")
        report = generate_template_report(target_date)
    
    # Fallback to template if LLM fails
    if report is None:
        print("LLM generation failed. Using template fallback.")
        report = generate_template_report(target_date)
    
    return report


def save_report(report_text, target_date=None, output_dir='reports'):
    """
    Save report to file and database
    """
    if target_date is None:
        target_date = date.today()
    
    # Save to file
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f'report_{target_date}.md')
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"Report saved to {filename}")
    
    # Save to database
    from src.logger import ActivityLogger
    logger = ActivityLogger()
    logger.save_report(target_date, report_text)
    
    return filename


# ==================== TESTING ====================

if __name__ == '__main__':
    import sys
    
    print("=== LLM Report Generator Test ===\n")
    
    # Test with template first (always works)
    print("1. Testing template report...")
    report = generate_report(method='template')
    print(report[:500])  # Print first 500 chars
    print("\n... (truncated)\n")
    
    # Try Gemini if API key available
    if os.getenv('GEMINI_API_KEY'):
        print("2. Testing Gemini API...")
        report = generate_report(method='gemini')
        if report:
            print("Gemini report generated successfully!")
            print(report[:500])
        else:
            print("Gemini generation failed.")
    else:
        print("2. Gemini API key not found. Skipping.")
    
    # Save report
    print("\n3. Saving report...")
    filename = save_report(report)
    print(f"Saved to: {filename}")
