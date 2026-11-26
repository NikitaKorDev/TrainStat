# Model vs TfL: live arrival prediction dashboard

A LightGBM model that tries to beat Transport for London's own arrival
predictions, and a live dashboard that scores the two against each other as
trains reach the platform.

TfL's arrival forecasts have systematic biases (for example, by line, time of
day and how far out the prediction is). Instead of predicting arrival time from
scratch, the model predicts TfL's *error* (the residual) and corrects the
official forecast by that amount.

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

## Included data

The repo ships `tfl_predictions.db` on purpose, so you can run the model and
dashboard right away instead of collecting data for days first. It holds
**247,125 recorded arrivals** (in both `train_stats` and `station_stats`)
captured from the TfL API between 5 and 10 September 2026.

## How it works

- **Residual target.** Each time a tracked train arrives (`At Platform` or
  `timeToStation <= 1`), the gap between TfL's prediction and the actual
  arrival is stored as `delta_seconds`. The model learns to predict that gap.
- **Features.** Cyclical time encoding (`time_sin`, `time_cos`), weekday,
  peak/off-peak, prediction lead time, destination, direction, and a rolling
  per-line error (`recent_line_delay`).
- **Retraining.** New arrivals are written to SQLite, and the model retrains
  in a background thread every 500 new samples (`RETRAIN_INTERVAL`).
- **Scoring.** For every arrival, whichever prediction (model or TfL) was
  closer wins. The dashboard shows the running score, win rate over time, and
  error statistics.

## Running it

Developed on Python 3.14.

```bash
pip install -r requirements.txt
python src/app.py
```

Run it from the repo root, since the database path is relative. Then open
<http://127.0.0.1:5051>. No API key is needed; the TfL arrivals endpoint is
public.

## Layout

```text
src/app.py                 dashboard: tracking loop, retraining, Flask server
src/templates/dashboard.html
src/main.py                data collector only (no model), logs arrivals to SQLite
src/AI.py                  earlier console version: track, train, compare
DE.py                      quick queries over the database
tfl_predictions.db         included sample data (see above)
```

## API

- `GET /` serves the dashboard.
- `GET /api/state` returns JSON: status (`starting`, `live`, `error`,
  `crashed`), scoreboard (`model`, `tfl`, `ties`), number of tracked vehicles,
  win-rate history, error statistics and recent events.

## Database schema

`train_stats`: `id`, `vehicle_id`, `line_id`, `delta_seconds`, `weekday`,
`peak_hour`, `lead_time`, `destination_name`, `direction`, `recorded_at`.

`station_stats`: `id`, `naptan_id`, `station_name`, `delta_seconds`,
`weekday`, `peak_hour`, `recorded_at`.

Missing columns are added automatically on startup, so older databases still
work.

## License

MIT, see [LICENSE](LICENSE).
