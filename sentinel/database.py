import sqlite3
from .config import DB_PATH

def connect():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with connect() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS flows (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            src_ip TEXT, dst_ip TEXT, protocol TEXT, dst_port INTEGER,
            duration REAL, packet_count INTEGER, byte_count INTEGER,
            mean_packet_size REAL, syn_count INTEGER, unique_dst_ports INTEGER,
            packets_per_second REAL, bytes_per_second REAL,
            anomaly_score REAL, ml_anomaly INTEGER, rule_alerts TEXT,
            severity TEXT, verdict TEXT)''')
        con.execute('''CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            event_type TEXT, severity TEXT, src_ip TEXT, details TEXT)''')

def insert_flow(row):
    cols = ",".join(row.keys())
    marks = ",".join("?" for _ in row)
    with connect() as con:
        con.execute(f"INSERT INTO flows ({cols}) VALUES ({marks})", tuple(row.values()))

def insert_event(timestamp, event_type, severity, src_ip, details):
    with connect() as con:
        con.execute("INSERT INTO events(timestamp,event_type,severity,src_ip,details) VALUES(?,?,?,?,?)",
                    (timestamp,event_type,severity,src_ip,details))

def read_flows(limit=1000):
    with connect() as con:
        return con.execute("SELECT * FROM flows ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

def read_events(limit=500):
    with connect() as con:
        return con.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

def clear_data():
    with connect() as con:
        con.execute("DELETE FROM flows")
        con.execute("DELETE FROM events")
