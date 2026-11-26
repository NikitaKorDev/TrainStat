"""
Model vs TfL — live dashboard (Updated for Advanced Feature Engineering)
------------------------------
Run:
    pip install -r requirements.txt
    python src/app.py   (from the repo root)
Then open http://127.0.0.1:5051
"""

import threading
import time
import traceback
from datetime import datetime, timezone
from collections import deque, defaultdict

import numpy as np
import lightgbm as lgb
import pandas as pd
import requests
import sqlite3
from flask import Flask, jsonify, render_template
from pandas.api.types import CategoricalDtype

DB_NAME = "tfl_predictions.db"
RETRAIN_INTERVAL = 500      
MIN_SAMPLES_TO_TRAIN = 100   
MAX_EVENTS = 60              
MAX_HISTORY_POINTS = 300     

# Global model state
model = None
cat_dtypes = {}
new_records_counter = 0

# Track the last 10 error offsets per line for real-time line health tracking
RECENT_LINE_ERRORS = defaultdict(lambda: deque(maxlen=10))

# Shared state the dashboard reads. Every mutation goes through STATE_LOCK.
STATE_LOCK = threading.Lock()
STATE = {
    "status": "starting",       
    "mode": "tube",
    "last_poll": None,
    "last_error": None,
    "score": {"model": 0, "tfl": 0, "ties": 0},
    "model_trained_on": 0,
    "tracked_count": 0,
    "events": [],               
    "win_rate_history": [],     
    "stats": {                  
        "duels": 0,
        "sum_tfl_off": 0.0,
        "sum_model_off": 0.0,
        "avg_tfl_off": 0.0,
        "avg_model_off": 0.0,
        "best_tfl": None,       
        "worst_tfl": None,      
        "best_model": None,     
        "worst_model": None,    
    },
}

app = Flask(__name__)


# --------------------------------------------------------------------------
# DB + model
# --------------------------------------------------------------------------

def init_db():
    """Initializes and safely upgrades SQLite database tables."""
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
        
        # Safely upgrade existing schema to support new ML features without breaking old data
        for col, dtype in [("lead_time", "REAL"), 
                           ("destination_name", "TEXT"), 
                           ("direction", "TEXT")]:
            try:
                cursor.execute(f"ALTER TABLE train_stats ADD COLUMN {col} {dtype}")
            except sqlite3.OperationalError:
                pass # Column already exists
        conn.commit()


def train_lgbm_model():
    """Loads DB history and retrains LightGBM model with locked categorical levels."""
    global model, cat_dtypes

    with sqlite3.connect(DB_NAME) as conn:
        # COALESCE protects your historical data that lacks the new features
        # We use a SQL window function to dynamically backfill 'recent_line_delay' on historical training data
        query = """
        SELECT 
            t.line_id, 
            s.naptan_id, 
            t.weekday, 
            t.peak_hour, 
            CAST(strftime('%H', t.recorded_at) AS INT) as hour,
            CAST(strftime('%M', t.recorded_at) AS INT) as minute,
            COALESCE(t.lead_time, 0) as lead_time,
            COALESCE(t.destination_name, 'unknown') as destination_name,
            COALESCE(t.direction, 'unknown') as direction,
            AVG(t.delta_seconds) OVER (
                PARTITION BY t.line_id 
                ORDER BY t.recorded_at 
                ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
            ) as recent_line_delay,
            t.delta_seconds
        FROM train_stats t
        JOIN station_stats s ON t.id = s.id
        """
        df = pd.read_sql_query(query, conn)

    if len(df) < MIN_SAMPLES_TO_TRAIN:
        print(f"[ML Engine] Skipping training: {len(df)}/{MIN_SAMPLES_TO_TRAIN} required samples.")
        return

    # Clean extreme tracking outliers (> 15 min delays)
    df = df[(df['delta_seconds'] >= -900) & (df['delta_seconds'] <= 900)].copy()

    # Feature Engineering
    df['recent_line_delay'] = df['recent_line_delay'].fillna(0)
    
    # Cyclic time encoding
    df['time_minutes_total'] = df['hour'] * 60 + df['minute']
    df['time_sin'] = np.sin(2 * np.pi * df['time_minutes_total'] / 1440)
    df['time_cos'] = np.cos(2 * np.pi * df['time_minutes_total'] / 1440)

    # Lock in unique categories across training & prediction to prevent schema mismatch
    cat_cols = ['line_id', 'naptan_id', 'destination_name', 'direction']
    for col in cat_cols:
        unique_cats = df[col].dropna().unique()
        cat_dtypes[col] = CategoricalDtype(categories=unique_cats, ordered=False)
        df[col] = df[col].astype(cat_dtypes[col])

    X = df[['line_id', 'naptan_id', 'destination_name', 'direction', 'weekday', 'peak_hour', 'time_sin', 'time_cos', 'lead_time', 'recent_line_delay']]
    y = df['delta_seconds']

    new_model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        objective='regression_l1', # Use MAE loss to avoid punishing rare heavy delays
        min_child_samples=15,
        verbose=-1
    )

    new_model.fit(X, y, categorical_feature=cat_cols)
    model = new_model
    print(f"[ML Engine] Model retrained successfully on {len(df)} records!")

    with STATE_LOCK:
        STATE["model_trained_on"] = len(df)


def predict_delta(line_id: str, naptan_id: str, dest_name: str, direction: str, 
                  weekday: int, peak_hour: bool, dt: datetime, lead_time: float, recent_line_delay: float) -> float:
    """Predicts expected error offset in seconds for a live train arrival."""
    if model is None or not cat_dtypes:
        return 0.0

    time_minutes_total = dt.hour * 60 + dt.minute
    time_sin = np.sin(2 * np.pi * time_minutes_total / 1440)
    time_cos = np.cos(2 * np.pi * time_minutes_total / 1440)

    sample = pd.DataFrame([{
        'line_id': line_id,
        'naptan_id': naptan_id,
        'destination_name': dest_name,
        'direction': direction,
        'weekday': weekday,
        'peak_hour': int(peak_hour),
        'time_sin': time_sin,
        'time_cos': time_cos,
        'lead_time': lead_time,
        'recent_line_delay': recent_line_delay
    }])

    for col in ['line_id', 'naptan_id', 'destination_name', 'direction']:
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


# --------------------------------------------------------------------------
# Dashboard state helpers
# --------------------------------------------------------------------------

def push_event(event: dict):
    with STATE_LOCK:
        STATE["events"].insert(0, event)
        del STATE["events"][MAX_EVENTS:]


def push_history_point():
    with STATE_LOCK:
        s = STATE["score"]
        decided = s["model"] + s["tfl"] + s["ties"]
        rate = s["model"] / decided if decided else 0.0
        STATE["win_rate_history"].append({
            "t": datetime.now(timezone.utc).isoformat(),
            "model_win_rate": rate,
            "n": decided,
        })
        del STATE["win_rate_history"][:-MAX_HISTORY_POINTS]


def update_accuracy_stats(abs_tfl: float, abs_model: float, line_id: str, station_name: str, when: datetime):
    entry_common = {
        "line_id": (line_id or "unknown").lower(),
        "station_name": station_name,
        "time": when.isoformat(),
    }
    with STATE_LOCK:
        s = STATE["stats"]
        s["duels"] += 1
        s["sum_tfl_off"] += abs_tfl
        s["sum_model_off"] += abs_model
        s["avg_tfl_off"] = round(s["sum_tfl_off"] / s["duels"], 1)
        s["avg_model_off"] = round(s["sum_model_off"] / s["duels"], 1)

        if s["best_tfl"] is None or abs_tfl < s["best_tfl"]["off"]:
            s["best_tfl"] = {"off": round(abs_tfl, 1), **entry_common}
        if s["worst_tfl"] is None or abs_tfl > s["worst_tfl"]["off"]:
            s["worst_tfl"] = {"off": round(abs_tfl, 1), **entry_common}
        if s["best_model"] is None or abs_model < s["best_model"]["off"]:
            s["best_model"] = {"off": round(abs_model, 1), **entry_common}
        if s["worst_model"] is None or abs_model > s["worst_model"]["off"]:
            s["worst_model"] = {"off": round(abs_model, 1), **entry_common}


# --------------------------------------------------------------------------
# Tracking loop
# --------------------------------------------------------------------------

def track_and_evaluate(mode: str = "tube", poll_interval: int = 15):
    global new_records_counter
    url = f"https://api.tfl.gov.uk/Mode/{mode}/Arrivals"
    tracked_predictions = {}

    with STATE_LOCK:
        STATE["mode"] = mode

    train_lgbm_model()

    print(f"\n🚀 Tracking & Real-Time ML Accuracy Evaluation Active [{mode}]")
    print("=" * 110)

    while True:
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            current_time = datetime.now(timezone.utc)

            with STATE_LOCK:
                STATE["status"] = "live"
                STATE["last_poll"] = current_time.isoformat()
                STATE["last_error"] = None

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
                        
                        # Add tracking context for rolling errors 
                        if line_id:
                            RECENT_LINE_ERRORS[line_id].append(tfl_error)

                        # 2. Absolute Error Comparison
                        abs_tfl = abs(tfl_error)
                        abs_model = abs(model_error)
                        diff = abs(abs_tfl - abs_model)

                        if abs_model < abs_tfl:
                            winner = "model"
                            winner_msg = f"🏆 Model (+{diff:.1f}s closer)"
                        elif abs_tfl < abs_model:
                            winner = "tfl"
                            winner_msg = f"🚌 TfL (+{diff:.1f}s closer)"
                        else:
                            winner = "tie"
                            winner_msg = "🤝 Tie"

                        weekday = pred_data['weekday']
                        peak = pred_data['peak']

                        # Save raw arrival metric to database
                        with sqlite3.connect(DB_NAME) as conn:
                            cursor = conn.cursor()
                            cursor.execute(
                                "INSERT INTO train_stats (vehicle_id, line_id, delta_seconds, weekday, peak_hour, lead_time, destination_name, direction) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                (vehicle_id, line_id, tfl_error, weekday, peak, pred_data['lead_time'], pred_data['dest_name'], pred_data['direction'])
                            )
                            cursor.execute(
                                "INSERT INTO station_stats (naptan_id, station_name, delta_seconds, weekday, peak_hour) VALUES (?, ?, ?, ?, ?)",
                                (naptan_id, station_name, tfl_error, weekday, peak)
                            )
                            conn.commit()

                        del tracked_predictions[track_key]
                        new_records_counter += 1

                        with STATE_LOCK:
                            STATE["score"][winner if winner != "tie" else "ties"] += 1
                            score_snapshot = dict(STATE["score"])

                        push_event({
                            "time": current_time.isoformat(),
                            "line_id": (line_id or "unknown").lower(),
                            "station_name": station_name,
                            "tfl_off": round(abs_tfl, 1),
                            "model_off": round(abs_model, 1),
                            "diff": round(diff, 1),
                            "winner": winner,
                        })
                        push_history_point()
                        update_accuracy_stats(abs_tfl, abs_model, line_id, station_name, current_time)

                        line_label = (line_id or "UNKNOWN").upper()
                        score_board = f"Score: Model {score_snapshot['model']} - {score_snapshot['tfl']} TfL"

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
                        lead_time = (raw_expected - current_time).total_seconds()
                        
                        dest_name = item.get("destinationName", "unknown").lower()
                        direction = item.get("direction", "unknown").lower()
                        
                        recent_delay = 0.0
                        if line_id and RECENT_LINE_ERRORS[line_id]:
                            recent_delay = sum(RECENT_LINE_ERRORS[line_id]) / len(RECENT_LINE_ERRORS[line_id])

                        predicted_offset = predict_delta(
                            line_id, naptan_id, dest_name, direction, 
                            wday, peak, current_time, lead_time, recent_delay
                        )

                        tracked_predictions[track_key] = {
                            'raw_expected': raw_expected,
                            'predicted_delta': predicted_offset,
                            'weekday': wday,
                            'peak': peak,
                            'lead_time': lead_time,
                            'dest_name': dest_name,
                            'direction': direction
                        }

            # Stale key cleanup (>10 mins old)
            stale_keys = [
                k for k, v in tracked_predictions.items()
                if (current_time - v['raw_expected']).total_seconds() > 600
            ]
            for k in stale_keys:
                del tracked_predictions[k]

            with STATE_LOCK:
                STATE["tracked_count"] = len(tracked_predictions)

        except Exception as e:
            with STATE_LOCK:
                STATE["status"] = "error"
                STATE["last_error"] = str(e)
            print(f"Loop error: {e}")

        time.sleep(poll_interval)


# --------------------------------------------------------------------------
# Flask routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/state")
def api_state():
    with STATE_LOCK:
        payload = dict(STATE)
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _run_tracker_safe(mode: str, poll_interval: int):
    try:
        track_and_evaluate(mode=mode, poll_interval=poll_interval)
    except BaseException as e:
        traceback.print_exc()
        with STATE_LOCK:
            STATE["status"] = "crashed"
            STATE["last_error"] = f"tracker thread stopped: {e}"


def main(port:int = 5051):
    init_db()
    tracker_thread = threading.Thread(
        target=_run_tracker_safe,
        kwargs={"mode": "tube", "poll_interval": 15},
        daemon=True,
    )
    tracker_thread.start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()