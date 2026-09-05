CREATE IF NOT EXISTS TABLE train_arrivals (
    record_id INT PRIMARY KEY,
    train_id INT NOT NULL,
    station_id INT NOT NULL,
    expected_arrival TEXT NOT NULL,
);

CREATE TABLE IF NOT EXISTS predictions_result (
    id INT FOREIGN KEY,
    train_id INT NOT NULL,
    station_id INT NOT NULL,
    prediction_drift TEXT,
)