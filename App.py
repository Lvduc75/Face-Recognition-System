import time
import threading
import cv2
import av
import streamlit as st
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode,
    RTCConfiguration,
)

from face_engine import FaceEngine
from database import Database
from ui.dashboard import render_dashboard
from ui.register import render_register, render_student_list
from ui.attendance import render_attendance


@st.cache_resource
def get_engine():
    return FaceEngine()


@st.cache_resource
def get_db():
    return Database()


class FaceVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.engine = get_engine()
        self.lock = threading.Lock()
        self.last_time = time.time()
        self.fps = 0.0
        self.known_faces = {}
        self.threshold = 0.5
        self.detect_max_side = 640
        self.latest_frame = None
        self.last_seen_face = False
        self.last_match = None
        self.last_recognized_match = None
        self.last_status = "No face detected yet."
        self.last_error = None

    def set_params(self, known_faces, threshold, detect_max_side=640):
        with self.lock:
            self.known_faces = known_faces
            self.threshold = threshold
            self.detect_max_side = detect_max_side

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        try:
            with self.lock:
                known_faces = self.known_faces
                threshold = self.threshold
                detect_max_side = self.detect_max_side

            result = self.engine.recognize(
                img,
                known_faces,
                threshold,
                max_side=detect_max_side,
            )

            now = time.time()
            dt = now - self.last_time
            if dt > 0:
                self.fps = 1.0 / dt
            self.last_time = now

            if result:
                bbox = tuple(int(value) for value in result["bbox"])
                matched_id = result["matched_id"]
                matched_name = result["matched_name"]
                score = result["score"]
                color = (0, 255, 0) if matched_id != "Unknown" else (0, 0, 255)

                x1, y1, w_box, h_box = bbox
                x2 = x1 + w_box
                y2 = y1 + h_box

                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                label = f"{matched_name} ({score:.2f})"
                cv2.putText(
                    img,
                    label,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
                result["label"] = label

            with self.lock:
                self.latest_frame = img.copy()
                self.last_seen_face = result is not None
                self.last_match = result
                if result and result.get("matched_id") != "Unknown":
                    self.last_recognized_match = result
                    self.last_status = f"Detected: {result['matched_name']} | Score: {result['score']:.2f}"
                elif result:
                    self.last_status = "Face detected, but not matched yet."
                else:
                    self.last_status = "No face detected yet."
                self.last_error = None
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
                self.last_status = f"Video error: {exc}"

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def main():
    st.set_page_config(page_title="Face Recognition Attendance", layout="wide")

    engine = get_engine()
    db = get_db()

    if "shared_state" not in st.session_state:
        st.session_state.shared_state = {
            "known_faces": db.get_all_students(),
            "threshold": 0.5,
            "latest_frame": None,
            "last_match": None,
            "fps": 0.0,
        }

    shared_state = st.session_state.shared_state

    st.sidebar.title("Face Recognition Attendance")

    threshold = st.sidebar.slider(
        "Similarity threshold", 0.2, 0.9, shared_state["threshold"], 0.01
    )
    shared_state["threshold"] = threshold

    quality = st.sidebar.selectbox("Quality", ["Low", "Medium", "High"], index=2)
    quality_presets = {
        "Low": {"width": 640, "height": 480, "fps": 15, "detect_max_side": 480},
        "Medium": {"width": 960, "height": 540, "fps": 20, "detect_max_side": 640},
        "High": {"width": 1280, "height": 720, "fps": 24, "detect_max_side": 720},
    }
    preset = quality_presets[quality]
    width = preset["width"]
    height = preset["height"]
    target_fps = preset["fps"]
    detect_max_side = preset["detect_max_side"]

    location = st.sidebar.text_input(
        "Location", value="Main gate - Zone A", disabled=True
    )

    status_placeholder = st.sidebar.empty()
    fps_placeholder = st.sidebar.empty()

    st.title("Face Recognition Attendance System")

    tab_live, tab_register, tab_attendance, tab_dashboard = st.tabs(
        ["Live", "Register", "Attendance", "Dashboard"]
    )

    webrtc_ctx = None
    processor = None

    with tab_live:
        webrtc_ctx = webrtc_streamer(
            key="face-recognition",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": []}),
            media_stream_constraints={
                "video": {
                    "width": {"ideal": width, "min": 320},
                    "height": {"ideal": height, "min": 240},
                    "frameRate": {"ideal": target_fps, "max": 30},
                },
                "audio": False,
            },
            video_processor_factory=FaceVideoProcessor,
            async_processing=True,
        )

        processor = webrtc_ctx.video_processor if webrtc_ctx else None
        if processor:
            processor.set_params(
                shared_state["known_faces"],
                threshold,
                detect_max_side=detect_max_side,
            )

        fps_value = 0.0
        last_error = None
        status_message = "No face detected yet."
        if processor:
            with processor.lock:
                fps_value = processor.fps
                last_error = processor.last_error
            status_message = processor.last_status
        shared_state["fps"] = fps_value

        if last_error:
            st.error(f"Video error: {last_error}")
        else:
            st.info(status_message)

        st.caption(f"FPS: {fps_value:.1f}")

    latest_frame = None
    if processor:
        with processor.lock:
            latest_frame = None if processor.latest_frame is None else processor.latest_frame.copy()

    shared_state["latest_frame"] = latest_frame

    with tab_register:
        saved = render_register(db, engine, latest_frame, shared_state["threshold"])
        if saved:
            shared_state["known_faces"] = db.get_all_students()

        deleted = render_student_list(db)
        if deleted:
            shared_state["known_faces"] = db.get_all_students()

    with tab_attendance:
        render_attendance(db, processor, location)

    with tab_dashboard:
        render_dashboard(db)

    if webrtc_ctx and webrtc_ctx.state.playing:
        status_placeholder.success("Camera: Running")
    else:
        status_placeholder.warning("Camera: Stopped")

    fps_placeholder.metric("FPS", f"{fps_value:.1f}")

    if webrtc_ctx and webrtc_ctx.state.playing:
        last_refresh = st.session_state.get("live_refresh_ts", 0.0)
        now = time.monotonic()
        if now - last_refresh >= 0.5:
            st.session_state.live_refresh_ts = now
            st.rerun()


if __name__ == "__main__":
    main()