import time
import sqlite3
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timezone
from pandas.api.types import CategoricalDtype

DB_NAME = "tfl_predictions.db"
RETRAIN_INTERVAL = 50       # Retrain model after every 50 new recorded arrivals
MIN_SAMPLES_TO_TRAIN = 100  # Minimum DB rows required to start ML corrections

# Global model state & statistics
model = None
cat_dtypes = {}
new_records_counter = 0
model_wins = 0
tfl_wins = 0
ties = 0


def init_db():
    """Initializes SQLite database tables if they do not exist."""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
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


def train_lgbm_model():
    """Loads DB history and retrains LightGBM model with locked categorical levels."""
    global model, cat_dtypes

    with sqlite3.connect(DB_NAME) as conn:
        query = """
        SELECT 
            t.line_id,
            s.naptan_id,
            t.weekday,
            t.peak_hour,
            CAST(strftime('%H', t.recorded_at) AS INT) as hour,
            CAST(strftime('%M', t.recorded_at) AS INT) as minute,
            t.delta_seconds
        FROM train_stats t
        JOIN station_stats s ON t.id = s.id
        """
        df = pd.read_sql_query(query, conn)

    if len(df) < MIN_SAMPLES_TO_TRAIN:
        print(f"[ML Engine] Skipping training: {len(df)}/{MIN_SAMPLES_TO_TRAIN} required samples.")
        return

    # Clean extreme tracking outliers (> 15 min delays)
    df = df[(df['delta_seconds'] >= -900) & (df['delta_seconds'] <= 900)]

    # Lock in unique categories across training & prediction to prevent schema mismatch
    for col in ['line_id', 'naptan_id']:
        unique_cats = df[col].dropna().unique()
        cat_dtypes[col] = CategoricalDtype(categories=unique_cats, ordered=False)
        df[col] = df[col].astype(cat_dtypes[col])

    X = df[['line_id', 'naptan_id', 'weekday', 'peak_hour', 'hour', 'minute']]
    y = df['delta_seconds']

    new_model = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        verbose=-1
    )

    new_model.fit(
        X, y,
        categorical_feature=['line_id', 'naptan_id']
    )

    model = new_model
    print(f"[ML Engine] Model retrained successfully on {len(df)} records!")


def predict_delta(line_id: str, naptan_id: str, weekday: int, peak_hour: bool, dt: datetime) -> float:
    """Predicts expected error offset in seconds for a live train arrival."""
    if model is None or not cat_dtypes:
        return 0.0

    sample = pd.DataFrame([{
        'line_id': line_id,
        'naptan_id': naptan_id,
        'weekday': weekday,
        'peak_hour': int(peak_hour),
        'hour': dt.hour,
        'minute': dt.minute
    }])

    for col in ['line_id', 'naptan_id']:
        if col in cat_dtypes:
            sample[col] = sample[col].astype(cat_dtypes[col])

    try:
        return float(model.predict(sample)[0])
    except Exception:
        return 0.0


def get_day_of_the_week(time_str: str) -> int:
    clean_str = time_str.split('.')[0].replace('Z', '')
    return datetime.strptime(clean_str, "%Y-%m-%dT%H:%M:%S").weekday()


def is_peak_hour(date_str: str, day_of_week: int) -> bool:
    hour = int(date_str.split("T")[1].split(":")[0])
    if 0 <= day_of_week < 5:
        return (5 < hour < 10) or (15 < hour < 20)
    return 11 < hour < 19


def parse_tfl_time(time_str: str) -> datetime:
    clean_str = time_str.split('.')[0].replace('Z', '')
    return datetime.strptime(clean_str, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def track_and_evaluate(mode: str = "tube", poll_interval: int = 15):
    global new_records_counter, model_wins, tfl_wins, ties
    url = f"https://api.tfl.gov.uk/Mode/{mode}/Arrivals"
    tracked_predictions = {}

    # Train initial model on program start
    train_lgbm_model()

    print(f"\n🚀 Tracking & Real-Time ML Accuracy Evaluation Active [{mode}]")
    print("=" * 110)

    while True:
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            current_time = datetime.now(timezone.utc)

            for item in data:
                vehicle_id = item.get("vehicleId")
                naptan_id = item.get("naptanId")
                station_name = item.get("stationName")
                line_id = item.get("lineId")
                current_loc = item.get("currentLocation")
                expected_str = item.get("expectedArrival")

                if not vehicle_id or vehicle_id == "000" or not expected_str:
                    continue

                track_key = (vehicle_id, naptan_id)

                # Train Arrived at Platform
                if current_loc == "At Platform" or item.get("timeToStation", 999) <= 1:
                    if track_key in tracked_predictions:
                        pred_data = tracked_predictions[track_key]
                        raw_expected = pred_data['raw_expected']
                        ml_predicted_delta = pred_data['predicted_delta']

                        # 1. Error Offsets
                        tfl_error = (current_time - raw_expected).total_seconds()
                        model_corrected_time = raw_expected + pd.Timedelta(seconds=ml_predicted_delta)
                        model_error = (current_time - model_corrected_time).total_seconds()

                        # 2. Absolute Error Comparison
                        abs_tfl = abs(tfl_error)
                        abs_model = abs(model_error)
                        diff = abs(abs_tfl - abs_model)

                        if abs_model < abs_tfl:
                            winner_msg = f"🏆 Model (+{diff:.1f}s closer)"
                            model_wins += 1
                        elif abs_tfl < abs_model:
                            winner_msg = f"🚌 TfL (+{diff:.1f}s closer)"
                            tfl_wins += 1
                        else:
                            winner_msg = "🤝 Tie"
                            ties += 1

                        weekday = pred_data['weekday']
                        peak = pred_data['peak']

                        # Save raw arrival metric to database
                        with sqlite3.connect(DB_NAME) as conn:
                            cursor = conn.cursor()
                            cursor.execute(
                                "INSERT INTO train_stats (vehicle_id, line_id, delta_seconds, weekday, peak_hour) VALUES (?, ?, ?, ?, ?)",
                                (vehicle_id, line_id, tfl_error, weekday, peak)
                            )
                            cursor.execute(
                                "INSERT INTO station_stats (naptan_id, station_name, delta_seconds, weekday, peak_hour) VALUES (?, ?, ?, ?, ?)",
                                (naptan_id, station_name, tfl_error, weekday, peak)
                            )
                            conn.commit()

                        del tracked_predictions[track_key]
                        new_records_counter += 1

                        line_label = (line_id or "UNKNOWN").upper()
                        score_board = f"Score: Model {model_wins} - {tfl_wins} TfL"
                        
                        print(
                            f"[{line_label:<10}] {station_name:<22} | "
                            f"TfL Off: {abs_tfl:5.1f}s | "
                            f"Model Off: {abs_model:5.1f}s | "
                            f"{winner_msg:<26} | {score_board}"
                        )

                        # Auto-retrain trigger
                        if new_records_counter >= RETRAIN_INTERVAL:
                            print(f"\n🔄 Captured {RETRAIN_INTERVAL} new arrivals. Retraining model...")
                            train_lgbm_model()
                            new_records_counter = 0

                # Train Approaching -> Generate Prediction
                else:
                    if track_key not in tracked_predictions:
                        raw_expected = parse_tfl_time(expected_str)
                        wday = get_day_of_the_week(expected_str)
                        peak = is_peak_hour(expected_str, wday)

                        predicted_offset = predict_delta(line_id, naptan_id, wday, peak, raw_expected)

                        tracked_predictions[track_key] = {
                            'raw_expected': raw_expected,
                            'predicted_delta': predicted_offset,
                            'weekday': wday,
                            'peak': peak
                        }

            # Stale key cleanup (>10 mins old)
            stale_keys = [
                k for k, v in tracked_predictions.items()
                if (current_time - v['raw_expected']).total_seconds() > 600
            ]
            for k in stale_keys:
                del tracked_predictions[k]

        except Exception as e:
            print(f"Loop error: {e}")

        time.sleep(poll_interval)


if __name__ == "__main__":
    init_db()
    track_and_evaluate(mode="tube", poll_interval=15)