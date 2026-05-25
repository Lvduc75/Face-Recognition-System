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

    def detect_faces(self, frame, max_side=640):
        if frame is None:
            return []

        detect_frame = np.asarray(frame)
        if detect_frame.size == 0:
            return []

        if detect_frame.dtype != np.uint8:
            detect_frame = np.clip(detect_frame, 0, 255).astype(np.uint8)

        if detect_frame.ndim == 2:
            detect_frame = cv2.cvtColor(detect_frame, cv2.COLOR_GRAY2BGR)
        elif detect_frame.ndim == 3:
            channels = detect_frame.shape[2]
            if channels == 4:
                detect_frame = cv2.cvtColor(detect_frame, cv2.COLOR_BGRA2BGR)
            elif channels == 3:
                detect_frame = np.ascontiguousarray(detect_frame)
            else:
                return []
        else:
            return []

        detect_frame = np.ascontiguousarray(detect_frame)
        if detect_frame.ndim != 3 or detect_frame.shape[2] != 3:
            return []

        height, width = detect_frame.shape[:2]
        if height <= 0 or width <= 0:
            return []

        scale = 1.0
        if max(height, width) > max_side:
            scale = max_side / float(max(height, width))
            detect_width = max(1, int(round(width * scale)))
            detect_height = max(1, int(round(height * scale)))
            detect_frame = cv2.resize(
                detect_frame,
                (detect_width, detect_height),
                interpolation=cv2.INTER_LINEAR,
            )
            detect_frame = np.ascontiguousarray(detect_frame)
            self.detector.setInputSize((detect_width, detect_height))
        else:
            self.detector.setInputSize((width, height))

        try:
            _, faces = self.detector.detect(detect_frame)
        except Exception:
            return []

        if faces is None:
            return []

        if scale != 1.0:
            faces = faces.copy()
            faces[:, :-1] /= scale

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
        bbox = np.asarray(face_data[0:4], dtype=np.float32)
        bbox = np.nan_to_num(bbox, nan=0.0, posinf=0.0, neginf=0.0)
        return tuple(int(round(value)) for value in bbox)

    def recognize(self, frame, known_faces, threshold=0.5, max_side=640):
        faces = self.detect_faces(frame, max_side=max_side)
        if faces is None or len(faces) == 0:
            return None

        face = faces[0]
        aligned = self.align_crop(frame, face)
        feature = self.extract_feature(aligned)

        if not known_faces:
            return {
                "bbox": self.get_bbox(face),
                "feature": feature,
                "matched_id": "Unknown",
                "matched_name": "Unknown",
                "score": 0.0,
            }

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
