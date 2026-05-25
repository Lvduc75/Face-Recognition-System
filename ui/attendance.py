import streamlit as st


def render_attendance(db, processor, location):
    st.subheader("Attendance check-in")

    current_match = None
    current_error = None
    if processor:
        with processor.lock:
            current_match = processor.last_match
            current_error = processor.last_error

    can_check_in = bool(current_match) and current_match.get("matched_id") != "Unknown"

    if current_error:
        st.error(f"Camera/inference error: {current_error}")

    if can_check_in:
        st.success(
            f"Detected: {current_match['matched_name']} ({current_match['score']:.2f})"
        )
    else:
        st.info("No known face matched yet.")

    if st.button("Check in", disabled=not can_check_in):
        db.log_attendance(
            current_match["matched_id"], location, float(current_match["score"])
        )
        st.success("Attendance logged.")

    st.markdown("### Recent attendance")
    recent = db.get_attendance_recent(limit=10)
    if recent:
        st.dataframe(recent, width="stretch", hide_index=True)
    else:
        st.caption("No attendance records yet.")
