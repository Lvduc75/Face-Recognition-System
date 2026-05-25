import streamlit as st


def render_attendance(db, last_match, location):
    st.subheader("Attendance check-in")

    can_check_in = bool(last_match) and last_match.get("matched_id") != "Unknown"

    if can_check_in:
        st.success(
            f"Detected: {last_match['matched_name']} ({last_match['score']:.2f})"
        )
    else:
        st.info("No known face detected yet.")

    if st.button("Check in", disabled=not can_check_in):
        db.log_attendance(
            last_match["matched_id"], location, float(last_match["score"])
        )
        st.success("Attendance logged.")

    st.markdown("### Recent attendance")
    recent = db.get_attendance_recent(limit=10)
    if recent:
        st.dataframe(recent, use_container_width=True)
    else:
        st.info("No attendance records yet.")
