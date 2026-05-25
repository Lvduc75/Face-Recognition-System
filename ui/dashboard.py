import streamlit as st


def render_dashboard(db):
    st.subheader("Attendance dashboard")

    total_students = db.get_students_count()
    valid_students = db.get_valid_students_count()
    attendance_today = db.get_attendance_today_count()
    latest_logs = db.get_attendance_recent(limit=5)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total students", total_students)
    col2.metric("Valid students", valid_students)
    col3.metric("Attendance today", attendance_today)

    st.markdown("### Latest attendance")
    if latest_logs:
        st.dataframe(latest_logs, width="stretch", hide_index=True)
    else:
        if valid_students == 0:
            st.warning("No valid student records found yet. Register a face first.")
        else:
            st.info("No attendance records yet.")
