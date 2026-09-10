# 🚇 Model vs TfL — Live Transit Prediction Dashboard

A high-performance real-time analytics dashboard and **residual error-correction machine learning pipeline** that compares custom LightGBM machine learning predictions against official Transport for London (TfL) live arrival forecasts.

---

## 🌟 Overview

Public transit APIs often exhibit systematic, predictable biases (e.g., overly optimistic clearance times during specific hours). This project acts as an intelligent wrapper around the **TfL Live Arrivals API**. It captures arrival telemetry, engineers advanced temporal and operational features, trains a LightGBM regressor on prediction errors (residuals), and pits its own corrected predictions against TfL in a real-time "duel" scoreboard.

```
┌─────────────────┐       ┌──────────────────┐       ┌──────────────────────┐
│  TfL Live API   │──────►│ Feature Engine & │──────►│  LightGBM Regressor  │
│ (/Mode/tube/...)│       │ SQLite Storage   │       │  (Predicts Residual) │
└─────────────────┘       └──────────────────┘       └──────────────────────┘
         │                                                       │
         └────────────────────────┬──────────────────────────────┘
                                  ▼
                         ┌──────────────────┐
                         │  Real-Time Duel  │
                         │  (Model vs TfL)  │
                         └──────────────────┘
```

---

## 🚀 Key Features

* **Residual Error Correction:** Instead of predicting arrival time from scratch, the model predicts the *error offset* of TfL's forecast, making convergence faster and more accurate.
* **Advanced Feature Engineering:**
  * **Cyclical Time Encoding:** Sine and cosine transformations for smooth hour/minute handling (`time_sin`, `time_cos`).
  * **Rolling Line Health Tracking:** Dynamic calculation of recent line-specific error buffers (`recent_line_delay`).
  * **Operational Context:** Incorporates `lead_time`, `destination_name`, `direction`, `weekday`, and peak/off-peak indicators.
* **Automated MLOps Loop:** Automatically collects historical data into SQLite (`train_stats`, `station_stats`) and triggers background model retraining every 500 new arrival samples (`RETRAIN_INTERVAL`).
* **Real-Time Duels & Scoring:** Tracks live arrivals as trains clear platforms (`At Platform` or `timeToStation <= 1`), logs wins/losses for both the Model and TfL, and compiles detailed performance metrics.
* **Flask Web Server:** Provides a live-updating API endpoint (`/api/state`) and dashboard interface.

---

## 🛠️ Tech Stack

* **Backend / Engine:** Python 3.10+, Flask, Threading
* **Machine Learning:** LightGBM (`lgb`), Pandas, NumPy
* **Database:** SQLite (`tfl_predictions_cloud.db`)
* **Data Source:** Transport for London (TfL) Open API

---

## 📦 Installation & Setup

### 1. Clone or Download Files
Ensure you have `app.py` and a `templates/dashboard.html` file in your working directory.

### 2. Install Dependencies
Create a `requirements.txt` file containing:
```text
flask==3.0.2
lightgbm==4.3.0
pandas==2.2.1
numpy==1.26.4
requests==2.31.0
```

Then install the dependencies:
```bash
pip install -r requirements.txt
```

---

## 💻 Running the Application

Start the Flask application and background tracking loop:

```bash
python app.py
```

Once running, open your browser and navigate to:
👉 **[http://127.0.0.1:5051](http://127.0.0.1:5051)**

---

## 📊 Database Schema

The SQLite database (`tfl_predictions_cloud.db`) automatically initializes and upgrades two primary tables:

### 1. `train_stats`
Tracks train-level arrival metrics, offsets, and engineered features:
* `id` (INTEGER PRIMARY KEY)
* `vehicle_id` (TEXT)
* `line_id` (TEXT)
* `delta_seconds` (REAL) - Actual error offset upon arrival
* `weekday` (INTEGER)
* `peak_hour` (BOOLEAN)
* `lead_time` (REAL)
* `destination_name` (TEXT)
* `direction` (TEXT)
* `recorded_at` (TIMESTAMP)

### 2. `station_stats`
Tracks location-specific historical error samples:
* `id` (INTEGER PRIMARY KEY)
* `naptan_id` (TEXT)
* `station_name` (TEXT)
* `delta_seconds` (REAL)
* `weekday` (INTEGER)
* `peak_hour` (BOOLEAN)
* `recorded_at` (TIMESTAMP)

---

## 🔌 API Endpoints

* **`GET /`**: Renders the live dashboard frontend (`dashboard.html`).
* **`GET /api/state`**: Returns a real-time JSON payload containing:
  * Current system status (`live`, `starting`, `error`, `crashed`)
  * Scoreboard (`model`, `tfl`, `ties`)
  * Active tracked vehicle count
  * Rolling win-rate history array
  * Global performance statistics (averages, best/worst deviations)
  * Recent event logs

---

## 🛡️ License

This project is open-source and intended for educational, research, and performance-analysis purposes.
