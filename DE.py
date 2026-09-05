import sqlite3

def make_cur(db_name:str = "tfl_predictions.db") -> sqlite3.Cursor:
    conn = sqlite3.connect(db_name)

    return conn.cursor()

def fetch_results():
    cur = make_cur()
    data = cur.execute("SELECT * FROM train_stats").fetchall()

    for item in data:
        print(item)
        print("")
        print("")

if __name__ == "__main__":
    fetch_results()