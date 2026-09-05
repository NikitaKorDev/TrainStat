import sqlite3 as sql

con = sql.connect("traindata.db")
cur = con.cursor()

cur.execute("CREATE TABLE IF NOT EXISTS test")