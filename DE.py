import sqlite3

def make_cur(db_name:str = "tfl_predictions.db") -> sqlite3.Cursor:
    conn = sqlite3.connect(db_name)

    return conn.cursor()

def average_wait_time():
    cur = make_cur("tfl_predictions_cloud.db")
    data = cur.execute("SELECT vehicle_id, AVG(delta_seconds) as avg_time FROM train_stats GROUP BY vehicle_id ORDER BY avg_time").fetchall()
    
    for item in data:
        print(f"Train id: {item[0]}| Average delta time: {item[1]}s")
def fetch_results(): 
    cur = make_cur("tfl_predictions_cloud.db")

    data = cur.execute("SELECT * FROM train_stats").fetchall()

    print(len(data))

if __name__ == "__main__":
    fetch_results()
    average_wait_time()