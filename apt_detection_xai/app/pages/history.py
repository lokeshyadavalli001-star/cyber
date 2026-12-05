"""Page 6: Detection History (SQLite Records & Exports)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_page_header
from src.reporting import generate_csv_report


def render(client: BackendClient) -> None:
    render_page_header(
        "Detection History & Audit Log",
        "Inspect previous detection sessions stored in SQLite, search historical threat events, and export CSV or PDF research reports.",
    )

    sessions = client.get_sessions(limit=50)
    if not sessions:
        st.info("No detection sessions recorded in SQLite yet. Run detection on the Threat Detection page.")
        return

    st.subheader("Recorded Detection Sessions")
    sess_df = pd.DataFrame(
        [
            {
                "Session ID": s["session_id"],
                "Timestamp (UTC)": s["created_at"],
                "Dataset": s["dataset_name"],
                "Synthetic": s["is_synthetic"],
                "Total": s["total_events"],
                "Benign": s["benign_count"],
                "Suspicious": s["suspicious_count"],
                "Malicious": s["malicious_count"],
                "High Risk": s["high_risk_count"],
            }
            for s in sessions
        ]
    )
    st.dataframe(sess_df, use_container_width=True, hide_index=True)

    st.subheader("Search & Filter Historical Events")
    session_options = {"All Sessions": None}
    for s in sessions:
        tag = "[SYNTH]" if s["is_synthetic"] else "[REAL]"
        session_options[f"{s['session_id']} | {s['dataset_name']} {tag} ({s['total_events']} events)"] = s["session_id"]

    c1, c2, c3, c4 = st.columns([1.4, 0.8, 0.8, 1.2])
    with c1:
        sel_sess_label = st.selectbox("Session", list(session_options.keys()))
        sel_session_id = session_options[sel_sess_label]
    with c2:
        cls_filter = st.selectbox("Predicted Class", ["All", "Malicious", "Suspicious", "Benign"], key="hist_cls")
    with c3:
        sev_filter = st.selectbox("Severity", ["All", "High", "Medium", "Low"], key="hist_sev")
    with c4:
        search_txt = st.text_input("Search ID / Host / User / Explanation", key="hist_search")

    events = client.get_events(
        session_id=sel_session_id,
        predicted_class=cls_filter,
        severity_level=sev_filter,
        search_text=search_txt.strip() or None,
        limit=500,
    )

    st.caption(f"Matched {len(events)} historical event record(s).")

    if events:
        ev_df = pd.DataFrame(
            [
                {
                    "Session": e["session_id"],
                    "Event ID": e["event_id"],
                    "Event Time": e["timestamp"],
                    "Host": e["host_id"],
                    "User": e["user_id"],
                    "Predicted": e["predicted_class"],
                    "Risk Score": e["risk_score"],
                    "Severity": e["severity_level"],
                    "APT Stages": ", ".join(e["apt_stages"]) if e["apt_stages"] else "None",
                    "Explanation": e["human_readable_explanation"],
                }
                for e in events
            ]
        )
        st.dataframe(ev_df, use_container_width=True, hide_index=True)

    # Export controls
    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        if events:
            filtered_csv = generate_csv_report(events)
            st.download_button(
                "Export Filtered Events (CSV)",
                data=filtered_csv,
                file_name="apt_history_filtered.csv",
                mime="text/csv",
            )
    target_session_for_report = sel_session_id or sessions[0]["session_id"]
    with ex2:
        st.download_button(
            f"Download Session CSV ({target_session_for_report})",
            data=client.download_csv_bytes(target_session_for_report),
            file_name=f"apt_detection_{target_session_for_report}.csv",
            mime="text/csv",
        )
    with ex3:
        st.download_button(
            f"Download Session PDF ({target_session_for_report})",
            data=client.download_pdf_bytes(target_session_for_report),
            file_name=f"apt_research_report_{target_session_for_report}.pdf",
            mime="application/pdf",
        )
