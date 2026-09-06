import requests
import json
import sqlite3
import time
from datetime import datetime, timezone

DB_NAME = "tfl_predictions.db"

def init_db():
    """Initializes SQLite database with separate tables for trains and stations."""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()

        # Table for individual train accuracy
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS train_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id TEXT,
                line_id TEXT,
                delta_seconds REAL,
                weekday INTEGER,
                peak_hour BOOLEAN,
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Table for station accuracy
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS station_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                naptan_id TEXT,
                station_name TEXT,
                delta_seconds REAL,
                weekday INTEGER,
                peak_hour BOOLEAN,
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()

def get_day_of_the_week(time_str:str) -> int:
    clean_str = time_str.split('.')[0].replace('Z', '')
    dt = datetime.strptime(clean_str, "%Y-%m-%dT%H:%M:%S")

    return dt.weekday()

def is_peak_hour(date:str, day_of_the_week:int) -> bool:
    hour = date.split("T")[1].split(":")[0]
    hour = int(hour)

    if 0 <= day_of_the_week < 5:
        if 5 < hour < 10 or 15 < hour < 20: 
            return True
        else:
            return False
        
    else:
        if 11 < hour < 19:
            return True
        else:
            return False  

def parse_tfl_time(time_str: str) -> datetime:
    """Parses TfL ISO 8601 timestamps into a UTC timezone-aware datetime."""
    clean_str = time_str.split('.')[0].replace('Z', '')
    dt = datetime.strptime(clean_str, "%Y-%m-%dT%H:%M:%S")
    return dt.replace(tzinfo=timezone.utc)

def track_predictions(mode: str = "tube", poll_interval: int = 15):
    """
    Main loop: Polls the API, tracks initial predictions, and saves the
    time delta to the database when a train arrives at the platform.
    """
    url = f"https://api.tfl.gov.uk/Mode/{mode}/Arrivals"
    tracked_predictions = {}

    print(f"Starting tracking loop for mode: {mode}. Press Ctrl+C to stop.")

    while True:
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            # Current time as UTC timezone-aware datetime
            current_time = datetime.now(timezone.utc)

            for item in data:
                vehicle_id = item.get("vehicleId")
                naptan_id = item.get("naptanId")
                station_name = item.get("stationName")
                line_id = item.get("lineId")
                current_loc = item.get("currentLocation")
                expected_str = item.get("expectedArrival")

                if not vehicle_id or vehicle_id == "000":
                    continue

                track_key = (vehicle_id, naptan_id)

                # Condition 1: Train has arrived at the platform
                if current_loc == "At Platform" or item.get("timeToStation", 999) <= 1:
                    if track_key in tracked_predictions:
                        predicted_time = tracked_predictions[track_key]

                        delta_seconds = (current_time - predicted_time).total_seconds()

                        day_of_the_week = get_day_of_the_week(expected_str)

                        peak_hour = is_peak_hour(expected_str, day_of_the_week)

                        try:
                            with sqlite3.connect(DB_NAME) as conn:
                                cursor = conn.cursor()
                                cursor.execute(
                                    "INSERT INTO train_stats (vehicle_id, line_id, delta_seconds, weekday, peak_hour) VALUES (?, ?, ?, ?, ?)",
                                    (vehicle_id, line_id, delta_seconds, day_of_the_week, peak_hour)
                                )
                                cursor.execute(
                                    "INSERT INTO station_stats (naptan_id, station_name, delta_seconds,  weekday, peak_hour) VALUES (?, ?, ?, ?, ?)",
                                    (naptan_id, station_name, delta_seconds, day_of_the_week, peak_hour)
                                )
                                conn.commit()
                                print("Commited changes")
                        finally:
                            # Always drop the tracked prediction, even if the DB write
                            # or the print below fails, so we don't reprocess it forever.
                            del tracked_predictions[track_key]

                        line_label = (line_id or "UNKNOWN").upper()
                        print(f"[{line_label}] Train {vehicle_id} arrived at {station_name}. Error Delta: {delta_seconds:+.1f}s")

                # Condition 2: Train is still approaching
                else:
                    if track_key not in tracked_predictions and expected_str:
                        tracked_predictions[track_key] = parse_tfl_time(expected_str)

            # Memory Cleanup
            stale_keys = [
                key for key, pred_time in tracked_predictions.items()
                if (current_time - pred_time).total_seconds() > 600
            ]
            for key in stale_keys:
                del tracked_predictions[key]

        except requests.exceptions.RequestException as e:
            print(f"API Error: {e}")
        except Exception as e:
            print(f"Processing Error: {e}")

        time.sleep(poll_interval)

if __name__ == "__main__":
    init_db()
    track_predictions(poll_interval=15)