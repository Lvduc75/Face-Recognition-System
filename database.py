import os
import sqlite3
import numpy as np


class Database:
    def __init__(self, db_name="face_system.db"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_path = os.path.join(base_dir, db_name)
        self.init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def init_db(self):
        conn = self._connect()
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                feature BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                location TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                score REAL,
                FOREIGN KEY (student_id) REFERENCES students (student_id)
            )
            """
        )

        conn.commit()
        conn.close()

    def save_student(self, name, feature):
        """
        Insert a new student record and return generated student_id, or None on failure.
        """
        try:
            conn = self._connect()
            cursor = conn.cursor()
            feature_blob = feature.tobytes()

            cursor.execute(
                """
                INSERT INTO students (name, feature)
                VALUES (?, ?)
                """,
                (name, feature_blob),
            )

            student_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return student_id
        except Exception:
            return None

    def delete_student(self, student_id):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM students WHERE student_id = ?", (int(student_id),))
        conn.commit()
        conn.close()

    def get_student_feature(self, student_id):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT feature FROM students WHERE student_id = ?", (int(student_id),)
        )
        row = cursor.fetchone()
        conn.close()

        if row:
            return np.frombuffer(row[0], dtype=np.float32).reshape(1, -1)
        return None

    def get_all_students(self):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT student_id, name, feature FROM students")
        rows = cursor.fetchall()
        conn.close()

        all_faces = {}
        for row in rows:
            student_id, name, feature_blob = row
            # Skip rows with missing student_id (avoid None)
            if student_id is None:
                continue
            feature = np.frombuffer(feature_blob, dtype=np.float32).reshape(1, -1)
            all_faces[int(student_id)] = {"name": name, "feature": feature}
        return all_faces

    def get_students_count(self):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM students")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def log_attendance(self, student_id, location, score):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO attendance (student_id, location, score)
            VALUES (?, ?, ?)
            """,
            (student_id, location, score),
        )
        conn.commit()
        conn.close()

    def get_attendance_recent(self, limit=10):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT student_id, location, timestamp, score
            FROM attendance
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        conn.close()

        records = []
        for row in rows:
            records.append(
                {
                    "student_id": row[0],
                    "location": row[1],
                    "timestamp": row[2],
                    "score": row[3],
                }
            )
        return records

    def get_attendance_today_count(self):
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE DATE(timestamp) = DATE('now', 'localtime')
            """
        )
        count = cursor.fetchone()[0]
        conn.close()
        return count
