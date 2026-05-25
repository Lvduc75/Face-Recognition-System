import os
import cv2
import numpy as np

# Tắt cảnh báo log OpenCV
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

class FaceEngine:
    def __init__(self, weights_path="weights"):
        """
        Khởi tạo mô hình YuNet (Detection) và SFace (Recognition)
        """
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        weights_dir = os.path.join(self.base_dir, weights_path)
        
        # Đường dẫn model
        detector_model = os.path.join(weights_dir, "face_detection_yunet_2023mar.onnx")
        recognizer_model = os.path.join(weights_dir, "face_recognition_sface_2021dec.onnx")

        if not os.path.exists(detector_model) or not os.path.exists(recognizer_model):
            raise FileNotFoundError("X LỖI: Thiếu file mô hình .onnx trong thư mục weights!")

        # 1. Khởi tạo detector (YuNet)
        # Kích thước (320, 320) là mặc định, sẽ được setInputSize lại khi xử lý frame
        self.detector = cv2.FaceDetectorYN.create(detector_model, "", (320, 320), 0.6, 0.3)
        
        # 2. Khởi tạo recognizer (SFace)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_model, "")

    def get_feature(self, frame):
        """
        Phát hiện khuôn mặt và trích xuất vector đặc trưng (feature vector)
        Trả về: (feature, face_coords) hoặc (None, None)
        """
        h, w, _ = frame.shape
        self.detector.setInputSize((w, h))
        
        # Phát hiện khuôn mặt
        _, faces = self.detector.detect(frame)
        
        if faces is not None:
            # Lấy khuôn mặt đầu tiên (faces[0])
            # Căn chỉnh và cắt khuôn mặt (Align and Crop)
            aligned_face = self.recognizer.alignCrop(frame, faces[0])
            # Trích xuất đặc trưng
            feature = self.recognizer.feature(aligned_face)
            return feature, faces[0]
        
        return None, None

    def compare(self, feature1, feature2):
        """
        So sánh độ tương đồng giữa 2 vector khuôn mặt bằng Cosine Similarity
        Trả về: Score (0.0 -> 1.0)
        """
        # Sử dụng chuẩn Cosine (SF_FR_COSINE)
        score = self.recognizer.match(feature1, feature2, cv2.FaceRecognizerSF_FR_COSINE)
        return score

    def get_bbox(self, face_data):
        """
        Hỗ trợ lấy tọa độ khung bao (bounding box) từ dữ liệu khuôn mặt
        """
        return face_data[0:4].astype(int)