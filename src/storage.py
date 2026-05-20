"""
storage.py — data layer for the attendance system.

Design: the app calls add_user(), get_users(), mark_attendance(), get_attendance().
Underneath, it tries the "real" databases named in the project (MySQL for the
attendance log, MongoDB for user profiles). If those aren't reachable, it falls
back automatically to a local SQLite file + a JSON file so the app still runs
with zero setup. The rest of the code never has to know which backend is active.
"""

import os
import json
import sqlite3
from datetime import datetime, date

# --- optional drivers: imported lazily so the app runs even if they're missing ---
try:
    import mysql.connector  # pip install mysql-connector-python
    _HAS_MYSQL = True
except ImportError:
    _HAS_MYSQL = False

try:
    from pymongo import MongoClient  # pip install pymongo
    _HAS_PYMONGO = True
except ImportError:
    _HAS_PYMONGO = False


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

SQLITE_PATH = os.path.join(DATA_DIR, "attendance.db")
USERS_JSON = os.path.join(DATA_DIR, "users.json")

# Read DB connection details from environment variables (with safe defaults).
MYSQL_CFG = {
    "host": os.environ.get("MYSQL_HOST", "localhost"),
    "user": os.environ.get("MYSQL_USER", "root"),
    "password": os.environ.get("MYSQL_PASSWORD", ""),
    "database": os.environ.get("MYSQL_DB", "attendance_system"),
}
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")


class Storage:
    def __init__(self):
        self.mysql_conn = None
        self.mongo_users = None
        self._init_attendance_backend()
        self._init_users_backend()

    # ---------------- attendance log (MySQL → SQLite) ----------------

    def _init_attendance_backend(self):
        if _HAS_MYSQL:
            try:
                # First connect without a database to create it if needed.
                tmp = mysql.connector.connect(
                    host=MYSQL_CFG["host"], user=MYSQL_CFG["user"],
                    password=MYSQL_CFG["password"]
                )
                cur = tmp.cursor()
                cur.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CFG['database']}")
                tmp.close()

                self.mysql_conn = mysql.connector.connect(**MYSQL_CFG)
                cur = self.mysql_conn.cursor()
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS attendance (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        user_id VARCHAR(64) NOT NULL,
                        name VARCHAR(128) NOT NULL,
                        marked_on DATE NOT NULL,
                        marked_at DATETIME NOT NULL,
                        UNIQUE KEY uniq_user_day (user_id, marked_on)
                    )
                """)
                self.mysql_conn.commit()
                print("[storage] Attendance log: using MySQL.")
                self.attendance_backend = "mysql"
                return
            except Exception as e:
                print(f"[storage] MySQL unavailable ({e}); falling back to SQLite.")

        # Fallback: SQLite
        conn = sqlite3.connect(SQLITE_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                marked_on TEXT NOT NULL,
                marked_at TEXT NOT NULL,
                UNIQUE (user_id, marked_on)
            )
        """)
        conn.commit()
        conn.close()
        self.attendance_backend = "sqlite"
        print("[storage] Attendance log: using SQLite (local file).")

    # ---------------- user profiles (MongoDB → JSON) ----------------

    def _init_users_backend(self):
        if _HAS_PYMONGO:
            try:
                client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")  # forces a real connection check
                self.mongo_users = client["attendance_system"]["users"]
                self.users_backend = "mongodb"
                print("[storage] User profiles: using MongoDB.")
                return
            except Exception as e:
                print(f"[storage] MongoDB unavailable ({e}); falling back to JSON.")

        self.users_backend = "json"
        if not os.path.exists(USERS_JSON):
            with open(USERS_JSON, "w") as f:
                json.dump([], f)
        print("[storage] User profiles: using JSON (local file).")

    # ---------------- public API ----------------

    def add_user(self, user_id, name):
        profile = {"user_id": str(user_id), "name": name,
                   "registered_at": datetime.now().isoformat()}
        if self.users_backend == "mongodb":
            self.mongo_users.update_one({"user_id": str(user_id)},
                                        {"$set": profile}, upsert=True)
        else:
            users = self._read_json_users()
            users = [u for u in users if u["user_id"] != str(user_id)]
            users.append(profile)
            with open(USERS_JSON, "w") as f:
                json.dump(users, f, indent=2)

    def get_users(self):
        if self.users_backend == "mongodb":
            return list(self.mongo_users.find({}, {"_id": 0}))
        return self._read_json_users()

    def get_user_name(self, user_id):
        for u in self.get_users():
            if u["user_id"] == str(user_id):
                return u["name"]
        return None

    def mark_attendance(self, user_id, name):
        """Mark today's attendance for a user. One mark per person per day."""
        today = date.today().isoformat()
        now = datetime.now().isoformat()
        if self.attendance_backend == "mysql":
            cur = self.mysql_conn.cursor()
            try:
                cur.execute(
                    "INSERT INTO attendance (user_id, name, marked_on, marked_at) "
                    "VALUES (%s, %s, %s, %s)",
                    (str(user_id), name, today, now))
                self.mysql_conn.commit()
                return True   # newly marked
            except mysql.connector.IntegrityError:
                return False  # already marked today
        else:
            conn = sqlite3.connect(SQLITE_PATH)
            try:
                conn.execute(
                    "INSERT INTO attendance (user_id, name, marked_on, marked_at) "
                    "VALUES (?, ?, ?, ?)",
                    (str(user_id), name, today, now))
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False
            finally:
                conn.close()

    def get_attendance(self, limit=200):
        if self.attendance_backend == "mysql":
            cur = self.mysql_conn.cursor()
            cur.execute("SELECT name, user_id, marked_on, marked_at "
                        "FROM attendance ORDER BY marked_at DESC LIMIT %s", (limit,))
            return cur.fetchall()
        else:
            conn = sqlite3.connect(SQLITE_PATH)
            rows = conn.execute(
                "SELECT name, user_id, marked_on, marked_at "
                "FROM attendance ORDER BY marked_at DESC LIMIT ?", (limit,)).fetchall()
            conn.close()
            return rows

    def _read_json_users(self):
        try:
            with open(USERS_JSON) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
