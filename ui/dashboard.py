import streamlit as st


def render_dashboard(db):
    st.subheader("Attendance dashboard")

    total_students = db.get_students_count()
    attendance_today = db.get_attendance_today_count()
    latest_logs = db.get_attendance_recent(limit=5)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total students", total_students)
    col2.metric("Attendance today", attendance_today)
    col3.metric("Latest logs", len(latest_logs))

    st.markdown("### Latest attendance")
    if latest_logs:
        st.dataframe(latest_logs, use_container_width=True)
    else:
        st.info("No attendance records yet.")
