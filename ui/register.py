import cv2
import streamlit as st


def _render_preview(frame, engine):
    if frame is None:
        st.info("Start the camera to preview a face.")
        return

    preview = frame.copy()
    faces = engine.detect_faces(preview)
    if faces is not None and len(faces) > 0:
        bbox = engine.get_bbox(faces[0])
        cv2.rectangle(
            preview,
            (bbox[0], bbox[1]),
            (bbox[0] + bbox[2], bbox[1] + bbox[3]),
            (0, 255, 0),
            2,
        )

    preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    st.image(preview_rgb, caption="Preview", use_container_width=True)


def render_register(db, engine, latest_frame, threshold):
    st.subheader("Register student")

    _render_preview(latest_frame, engine)

    name = st.text_input("Name")

    if st.button("Register"):
        if latest_frame is None:
            st.error("No camera frame available yet.")
            return False
        if not name:
            st.error("Name is required.")
            return False

        faces = engine.detect_faces(latest_frame)
        if faces is None or len(faces) == 0:
            st.error("No face detected. Please face the camera and try again.")
            return False

        aligned = engine.align_crop(latest_frame, faces[0])
        feature = engine.extract_feature(aligned)

        new_id = db.save_student(name, feature)
        if new_id is not None:
            st.success(f"Student registered successfully. ID: {new_id}")
            return True

        st.error("Failed to save student. Try again.")
        return False

    return False


def render_student_list(db):
    st.subheader("Student management")

    students = db.get_all_students()
    if not students:
        st.info("No students registered yet.")
        return None

    table = [
        {"student_id": student_id, "name": data["name"]}
        for student_id, data in students.items()
    ]
    st.dataframe(table, use_container_width=True)

    options = [""] + [f"{sid} - {data['name']}" for sid, data in students.items()]
    selected = st.selectbox("Delete student", options)
    if st.button("Delete"):
        if selected:
            sid = int(selected.split(" - ")[0])
            db.delete_student(sid)
            st.success("Student deleted.")
            return sid
        st.warning("Select a student to delete.")

    return None
