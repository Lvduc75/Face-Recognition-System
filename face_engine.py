import os
import cv2
import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


class FaceEngine:
    def __init__(self, weights_path="weights", det_score=0.6, nms_threshold=0.3):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        weights_dir = os.path.join(base_dir, weights_path)

        detector_model = os.path.join(weights_dir, "face_detection_yunet_2023mar.onnx")
        recognizer_model = os.path.join(weights_dir, "face_recognition_sface_2021dec.onnx")

        if not os.path.exists(detector_model) or not os.path.exists(recognizer_model):
            raise FileNotFoundError("Missing ONNX model files in weights/")

        self.detector = cv2.FaceDetectorYN.create(
            detector_model,
            "",
            (320, 320),
            det_score,
            nms_threshold,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_model, "")

    def detect_faces(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        return faces

    def align_crop(self, frame, face):
        return self.recognizer.alignCrop(frame, face)

    def extract_feature(self, aligned_face):
        return self.recognizer.feature(aligned_face)

    def compare(self, feature1, feature2):
        return self.recognizer.match(
            feature1, feature2, cv2.FaceRecognizerSF_FR_COSINE
        )

    def get_bbox(self, face_data):
        return face_data[0:4].astype(int)

    def recognize(self, frame, known_faces, threshold=0.5):
        faces = self.detect_faces(frame)
        if faces is None or len(faces) == 0:
            return None

        face = faces[0]
        aligned = self.align_crop(frame, face)
        feature = self.extract_feature(aligned)

        matched_id = "Unknown"
        matched_name = "Unknown"
        max_score = 0.0

        for student_id, data in known_faces.items():
            score = self.compare(feature, data["feature"])
            if score > max_score:
                max_score = score
                if score > threshold:
                    matched_id = student_id
                    matched_name = data["name"]

        return {
            "bbox": self.get_bbox(face),
            "feature": feature,
            "matched_id": matched_id,
            "matched_name": matched_name,
            "score": float(max_score),
        }
