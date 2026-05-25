import sqlite3
import numpy as np
import os

class DatabaseManager:
    def __init__(self, db_name="face_system.db"):
        """
        Khởi tạo kết nối SQLite và tạo bảng nếu chưa tồn tại.
        """
        self.db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), db_name)
        self.init_db()

    def init_db(self):
        """
        Tạo bảng 'students' để lưu thông tin định danh và đặc trưng AI.
        Tạo bảng 'attendance' để lưu lịch sử điểm danh.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Bảng lưu trữ vân tay khuôn mặt
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                feature BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Bảng lưu lịch sử điểm danh (Kết hợp Mã SV + Location)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                location TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                score REAL,
                FOREIGN KEY (student_id) REFERENCES students (student_id)
            )
        ''')
        
        conn.commit()
        conn.close()

    def save_student(self, student_id, name, feature):
        """
        Lưu hoặc cập nhật thông tin sinh viên và vector đặc trưng vào DB.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Chuyển vector từ numpy array sang bytes để lưu vào BLOB
            feature_blob = feature.tobytes()
            
            cursor.execute('''
                INSERT OR REPLACE INTO students (student_id, name, feature)
                VALUES (?, ?, ?)
            ''', (student_id, name, feature_blob))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Lỗi khi lưu Database: {e}")
            return False

    def get_student_feature(self, student_id):
        """
        Truy vấn vector đặc trưng của một sinh viên cụ thể (Phục vụ xác thực 1:1)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT feature FROM students WHERE student_id = ?", (student_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            # Chuyển đổi ngược từ bytes sang numpy array (SFace dùng float32)
            return np.frombuffer(row[0], dtype=np.float32).reshape(1, -1)
        return None

    def get_all_students(self):
        """
        Lấy danh sách toàn bộ sinh viên để nạp vào RAM (Phục vụ nhận diện 1:N)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT student_id, name, feature FROM students")
        rows = cursor.fetchall()
        conn.close()
        
        all_faces = {}
        for row in rows:
            student_id, name, feature_blob = row
            feature = np.frombuffer(feature_blob, dtype=np.float32).reshape(1, -1)
            all_faces[student_id] = {"name": name, "feature": feature}
        return all_faces

    def log_attendance(self, student_id, location, score):
        """
        Ghi lại lịch sử điểm danh thành công theo yêu cầu team Security.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO attendance (student_id, location, score)
            VALUES (?, ?, ?)
        ''', (student_id, location, score))
        conn.commit()
        conn.close()