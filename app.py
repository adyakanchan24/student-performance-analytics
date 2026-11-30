"""AI-Powered Student Performance Analytics (PS2) — Streamlit Web Application."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from modules.ai_analysis import (
    AIAnalysisResult,
    generate_overall_ai_insights,
    generate_student_ai_insights,
    get_gemini_api_key,
)
from modules.data_cleaning import CleaningReport, clean_student_data
from data_entry import (
    build_quick_entry_template,
    compose_dataset,
    empty_records_df,
    load_saved_records,
    merge_manual_records,
    prepare_new_records,
    quick_entry_to_rows,
    rejection_summary,
    save_records,
)
from modules.data_loader import DEFAULT_DATASET_PATH, REQUIRED_COLUMNS, load_csv
from modules.mathematical_analysis import (
    CAUSATION_DISCLAIMER,
    REGRESSION_ESTIMATE_DISCLAIMER,
    compute_full_statistics,
    compute_student_profile,
)
from modules.report_generator import (
    export_at_risk_csv_bytes,
    export_dataframe_to_csv_bytes,
    export_json_summary_bytes,
    generate_overall_pdf_report,
    generate_student_pdf_report,
)
from modules.risk_analysis import (
    ATTENDANCE_RISK_THRESHOLD,
    MARKS_RISK_THRESHOLD,
    RISK_ATTENDANCE,
    RISK_CRITICAL_ACADEMIC,
    RISK_DISCLAIMER,
    RISK_HIGH_PRIORITY,
    RISK_NONE,
    identify_at_risk_students,
    summarize_risk_metrics,
)
from modules.visualizations import (
    plot_attendance_vs_marks_scatter,
    plot_marks_histogram,
    plot_regression_trend,
    plot_risk_distribution_donut,
    plot_semester_line,
    plot_student_semester_trend,
    plot_student_subject_bar,
    plot_subject_boxplot,
    plot_subject_mean_bar,
    plot_subject_variance_bar,
)

PAGES = [
    "Home / Dashboard",
    "Dataset Explorer",
    "Student Data Entry",
    "Mathematical Analysis",
    "Student Performance Analysis",
    "At-Risk Student Identification",
    "AI Insights and Recommendations",
    "Download Reports",
]

MODE_EXISTING = "Existing dataset (add records)"
MODE_NEW = "New dataset (start from scratch)"


def _inject_custom_css() -> None:
    """Apply clean university BI dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .header-banner {
            background: linear-gradient(135deg, #1B365D 0%, #2563EB 100%);
            padding: 1.35rem 1.75rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(27, 54, 93, 0.12);
        }
        .header-banner h1 {
            color: #FFFFFF !important;
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .header-banner p {
            color: #DBEAFE;
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1B365D;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .kpi-card.accent-blue { border-top-color: #3B82F6; }
        .kpi-card.accent-green { border-top-color: #16A34A; }
        .kpi-card.accent-orange { border-top-color: #EA580C; }
        .kpi-card.accent-red { border-top-color: #DC2626; }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .risk-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .risk-high { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
        .risk-critical { background: #FEF2F2; color: #DC2626; border: 1px solid #FECACA; }
        .risk-att { background: #FFEDD5; color: #C2410C; border: 1px solid #FDBA74; }
        .risk-none { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent: str = "",
) -> str:
    accent_cls = f" {accent}" if accent else ""
    return (
        f'<div class="kpi-card{accent_cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def _risk_badge_html(category: str) -> str:
    cls_map = {
        RISK_HIGH_PRIORITY: "risk-high",
        RISK_CRITICAL_ACADEMIC: "risk-critical",
        RISK_ATTENDANCE: "risk-att",
        RISK_NONE: "risk-none",
    }
    cls = cls_map.get(category, "risk-none")
    return f'<span class="risk-badge {cls}">{category}</span>'


def _load_base_raw(uploaded_file: Any) -> tuple[Optional[pd.DataFrame], Optional[str], str]:
    """Load the default or uploaded CSV (raw, before cleaning)."""
    if uploaded_file is not None:
        raw_df, err = load_csv(uploaded_file)
        return raw_df, err, f"Uploaded CSV ({uploaded_file.name})"
    raw_df, err = load_csv(DEFAULT_DATASET_PATH)
    return raw_df, err, "Default Dataset (PS2_synthetic_student_performance.csv)"


def _entry_state_key(mode: str, uploaded_file: Any) -> str:
    """Session key holding manually entered rows for the active data source."""
    if mode == MODE_NEW:
        return "manual_rows_new"
    if uploaded_file is not None:
        return f"manual_rows_upload_{uploaded_file.name}"
    return "manual_rows_default"


def _ensure_entry_state(state_key: str) -> None:
    if state_key in st.session_state:
        return
    # Rows added to the default dataset survive app restarts (data/added_student_records.csv).
    st.session_state[state_key] = (
        load_saved_records() if state_key == "manual_rows_default" else empty_records_df()
    )


def _clear_ai_caches() -> None:
    """Data changed -> cached AI summaries are stale."""
    for key in list(st.session_state.keys()):
        if key == "overall_ai_cache" or key.startswith(("student_ai_", "ai_page_student_")):
            del st.session_state[key]


def _build_active_dataset(
    mode: str,
    base_raw: Optional[pd.DataFrame],
    base_err: Optional[str],
    base_name: str,
    manual_df: pd.DataFrame,
) -> tuple[Optional[pd.DataFrame], Optional[CleaningReport], Optional[str], str]:
    """Combine base data + manual entries, then validate and clean."""
    if mode == MODE_NEW:
        dataset_name = "New Dataset (manual entry)"
        if manual_df.empty:
            return None, None, (
                "Your new dataset has no records yet. Open **Student Data Entry** "
                "in the sidebar to add students."
            ), dataset_name
        raw_df = manual_df.copy()
    else:
        dataset_name = base_name
        if base_err is not None or base_raw is None:
            return None, None, base_err, dataset_name
        raw_df = compose_dataset(base_raw, manual_df)
        if not manual_df.empty:
            dataset_name = f"{base_name} + {len(manual_df)} manually added record(s)"

    cleaned_df, report = clean_student_data(raw_df)
    if cleaned_df.empty:
        return (
            None,
            report,
            (
                f"All {report.total_raw_records} record(s) in the dataset failed validation "
                "and were rejected. Please inspect your values."
            ),
            dataset_name,
        )
    return cleaned_df, report, None, dataset_name


def _get_or_compute_overall_ai(
    stats: Dict[str, Any],
    risk_summary: Dict[str, Any],
    dataset_signature: str,
    force_gemini: bool = False,
) -> AIAnalysisResult:
    """Cache overall AI/fallback result per dataset signature unless refreshed."""
    cache_key = "overall_ai_cache"
    cached = st.session_state.get(cache_key)
    if (
        not force_gemini
        and cached is not None
        and cached.get("signature") == dataset_signature
    ):
        return cached["result"]

    if force_gemini:
        result = generate_overall_ai_insights(stats, risk_summary)
    else:
        # Automatic startup/page view checks API key first; if absent, uses fallback cleanly
        # without making unsolicited slow network calls on every tab switch.
        key = get_gemini_api_key()
        if key:
            result = generate_overall_ai_insights(stats, risk_summary, api_key=key)
        else:
            result = generate_overall_ai_insights(stats, risk_summary, api_key="")
    st.session_state[cache_key] = {"signature": dataset_signature, "result": result}
    return result


def _render_ai_result_cards(ai_result: AIAnalysisResult) -> None:
    """Render structured 6-key AI/fallback JSON output cleanly."""
    if ai_result.is_ai_generated:
        st.success(f"Source: {ai_result.source_label}")
    else:
        st.warning(f"Source: {ai_result.source_label}")
        if ai_result.error_message:
            st.info(ai_result.error_message)

    st.markdown("#### Overall Academic Summary")
    st.write(ai_result.data["overall_summary"])

    st.markdown("#### Performance Trend Interpretation")
    st.write(ai_result.data["trend_interpretation"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Strengths")
        for item in ai_result.data["strengths"]:
            st.markdown(f"- :green[{item}]")

        st.markdown("#### Risk Observations")
        for item in ai_result.data["risk_observations"]:
            st.markdown(f"- :orange[{item}]")

    with col2:
        st.markdown("#### Areas Requiring Improvement")
        for item in ai_result.data["weaknesses"]:
            st.markdown(f"- :red[{item}]")

        st.markdown("#### Practical Academic Recommendations")
        for item in ai_result.data["recommendations"]:
            st.markdown(f"- {item}")

    with st.expander("View Validated Structured JSON Output"):
        st.json(ai_result.data)


def render_home_dashboard(
    filtered_df: pd.DataFrame,
    filtered_stats: Dict[str, Any],
    filtered_risk_df: pd.DataFrame,
    filtered_risk_summary: Dict[str, Any],
    dataset_name: str,
) -> None:
    """Page 1: Home / Dashboard with 6 KPI cards and all 8 interactive Plotly charts."""
    st.subheader("Executive Academic Overview")
    st.caption(f"Active source: **{dataset_name}** | Showing {filtered_stats['total_records']:,} filtered records.")

    corr_rec = filtered_stats["corr_record_level"]
    unique_at_risk = filtered_risk_summary["unique_students_ever_at_risk"]
    at_risk_sem_records = filtered_risk_summary["at_risk_records_count"]
    total_students = filtered_stats["unique_students"]
    risk_accent = "accent-red" if unique_at_risk > 0 else "accent-green"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            _kpi_card(
                "Total Students",
                f"{total_students}",
                f"{filtered_stats['unique_semesters']} semesters | {filtered_stats['unique_subjects']} subjects",
                accent="",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        mean_marks = filtered_stats["overall_mean_marks"]
        st.markdown(
            _kpi_card(
                "Overall Average Marks",
                f"{mean_marks:.2f} / 100",
                f"Std Dev (ddof=0): {filtered_stats['overall_std_marks']:.2f}",
                accent="accent-green" if mean_marks >= 60 else "accent-orange",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        mean_att = filtered_stats["overall_mean_attendance"]
        st.markdown(
            _kpi_card(
                "Average Attendance",
                f"{mean_att:.2f}%",
                "Benchmark threshold: 75.0%",
                accent="accent-green" if mean_att >= 75 else "accent-orange",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(
            _kpi_card(
                "Students At Risk",
                f"{unique_at_risk}",
                f"{at_risk_sem_records} student-semester flags across selected data",
                accent=risk_accent,
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _kpi_card(
                "Overall Marks Variance",
                f"{filtered_stats['overall_variance_marks']:.2f}",
                "Population variance (NumPy ddof=0)",
                accent="accent-blue",
            ),
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            _kpi_card(
                "Attendance–Marks Correlation",
                f"{corr_rec.coefficient:+.4f}",
                f"{corr_rec.interpretation} (not causation)",
                accent="accent-blue",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 8 Required Interactive Charts in clean 2-column layout
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(plot_subject_mean_bar(filtered_stats["subject_summary_df"]), width="stretch")
    with r1c2:
        st.plotly_chart(plot_subject_boxplot(filtered_df), width="stretch")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(plot_semester_line(filtered_stats["semester_summary_df"]), width="stretch")
    with r2c2:
        st.plotly_chart(plot_regression_trend(filtered_stats["linear_trend"]), width="stretch")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(plot_attendance_vs_marks_scatter(filtered_df), width="stretch")
    with r3c2:
        st.plotly_chart(plot_risk_distribution_donut(filtered_risk_df), width="stretch")

    r4c1, r4c2 = st.columns(2)
    with r4c1:
        st.plotly_chart(plot_marks_histogram(filtered_df), width="stretch")
    with r4c2:
        st.plotly_chart(plot_subject_variance_bar(filtered_stats["subject_summary_df"]), width="stretch")


def _entry_widget(col: str, key: str, subjects: list[str]) -> Any:
    """Input widget for one required column, chosen by column name."""
    label = col.replace("_", " ").title()
    lc = col.lower()
    if col == "student_id":
        return st.text_input(label, key=key, placeholder="e.g. STU121")
    if col == "semester":
        return st.number_input(label, min_value=1, max_value=20, value=1, step=1, key=key)
    if col == "subject":
        try:
            return st.selectbox(
                label, subjects, index=None, accept_new_options=True,
                placeholder="Pick or type a subject", key=key,
            )
        except TypeError:  # older Streamlit without accept_new_options
            return st.text_input(label, key=key, placeholder="Type a subject")
    if "mark" in lc or "attend" in lc:
        return st.number_input(
            f"{label} (0-100)", min_value=0.0, max_value=100.0, value=None,
            step=0.5, key=key, placeholder="0 - 100",
        )
    return st.text_input(label, key=key)


def _handle_submission(
    new_rows: pd.DataFrame,
    base_raw: Optional[pd.DataFrame],
    state_key: str,
    overwrite: bool,
    persist: bool,
) -> bool:
    """Validate and store new rows. Returns True when something was added."""
    manual_df = st.session_state[state_key]
    result = prepare_new_records(new_rows, base_raw, manual_df, overwrite)

    problems = []
    if not result.rejected.empty:
        problems.append(f"{len(result.rejected)} rejected ({rejection_summary(result.report)})")
    if not result.skipped_duplicates.empty:
        problems.append(
            f"{len(result.skipped_duplicates)} skipped because that student/semester/subject "
            "already exists (tick 'Overwrite' to replace it)"
        )

    if result.added.empty:
        st.error("Nothing was added. " + ("; ".join(problems) if problems else " ".join(result.notes)))
        if not result.rejected.empty:
            st.dataframe(result.rejected, hide_index=True, width="stretch")
        return False

    st.session_state[state_key] = merge_manual_records(manual_df, result.added)
    if persist:
        save_records(st.session_state[state_key])
    _clear_ai_caches()

    msg = f"Added {len(result.added)} record(s)."
    if result.replaced_count:
        msg += f" {result.replaced_count} existing record(s) were overwritten."
    if problems:
        st.session_state["entry_flash"] = ("warning", msg + " Also: " + "; ".join(problems), result.rejected)
    else:
        st.session_state["entry_flash"] = ("success", msg, None)
    return True


def render_data_entry(
    mode: str,
    state_key: str,
    base_raw: Optional[pd.DataFrame],
    base_err: Optional[str],
    base_name: str,
    persist: bool,
) -> None:
    """Page: add student records to the existing dataset or build a new one."""
    st.subheader("Student Data Entry")

    flash = st.session_state.pop("entry_flash", None)
    if flash:
        level, message, rejected = flash
        getattr(st, level)(message)
        if rejected is not None and not rejected.empty:
            st.dataframe(rejected, hide_index=True, width="stretch")

    if mode == MODE_EXISTING:
        if base_err is not None or base_raw is None:
            st.error(f"The existing dataset could not be loaded: {base_err}")
            st.info("Switch to **New dataset** in the sidebar to start from scratch instead.")
            return
        st.caption(f"Adding records to: **{base_name}**")
        if persist:
            st.caption(
                "New records are saved in `data/added_student_records.csv`; "
                "the original CSV is never modified."
            )
        else:
            st.caption("Records added to an uploaded CSV last for this session. Download them from 'Manage' to keep them.")
    else:
        st.caption("Building a **new dataset**. Records live in this session; download the CSV from 'Manage' to keep it.")

    manual_df: pd.DataFrame = st.session_state[state_key]
    known_subjects: list[str] = []
    if base_raw is not None and "subject" in base_raw.columns:
        known_subjects += base_raw["subject"].dropna().astype(str).str.strip().tolist()
    if not manual_df.empty:
        known_subjects += manual_df["subject"].dropna().astype(str).tolist()
    known_subjects = sorted(set(known_subjects))

    overwrite = st.checkbox(
        "Overwrite if the same student / semester / subject already exists",
        value=False,
        help="Off: duplicates are skipped. On: the new values replace the old record.",
    )

    tab_quick, tab_single, tab_bulk, tab_manage = st.tabs(
        [
            "Quick Entry (one student, one semester)",
            "Single Record",
            "Bulk CSV Upload",
            f"Manage Entered Records ({len(manual_df)})",
        ]
    )

    # ---- Quick entry -------------------------------------------------
    with tab_quick:
        st.write("Enter the student and semester once, then fill marks and attendance for each subject.")
        version = st.session_state.get("qe_version", 0)
        c1, c2 = st.columns(2)
        sid = c1.text_input("Student ID", key=f"qe_sid_{version}", placeholder="e.g. STU121")
        sem = c2.number_input("Semester", min_value=1, max_value=20, value=1, step=1, key=f"qe_sem_{version}")

        value_cols = [c for c in REQUIRED_COLUMNS if c not in ("student_id", "semester")]
        col_cfg = {}
        for c in value_cols:
            if "mark" in c.lower() or "attend" in c.lower():
                col_cfg[c] = st.column_config.NumberColumn(
                    c.replace("_", " ").title() + " (0-100)", min_value=0.0, max_value=100.0, step=0.5
                )
            elif c == "subject":
                col_cfg[c] = st.column_config.TextColumn("Subject")
        table = st.data_editor(
            build_quick_entry_template(known_subjects),
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config=col_cfg,
            key=f"qe_editor_{version}",
        )
        st.caption("Subjects with no marks/attendance typed are ignored. Add rows with the + at the bottom of the table.")
        if st.button("Add Records", type="primary", key="qe_add"):
            if not sid.strip():
                st.error("Please enter a Student ID.")
            else:
                rows = quick_entry_to_rows(table, sid, int(sem))
                if _handle_submission(rows, base_raw, state_key, overwrite, persist):
                    st.session_state["qe_version"] = version + 1
                    st.rerun()

    # ---- Single record -----------------------------------------------
    with tab_single:
        with st.form("single_record_form", clear_on_submit=True):
            values = {c: _entry_widget(c, f"sr_{c}", known_subjects) for c in REQUIRED_COLUMNS}
            submitted = st.form_submit_button("Add Record", type="primary")
        if submitted:
            if _handle_submission(pd.DataFrame([values]), base_raw, state_key, overwrite, persist):
                st.rerun()

    # ---- Bulk CSV upload ---------------------------------------------
    with tab_bulk:
        st.write("Upload many student records at once. Each row must contain all required fields.")
        st.caption(f"Required columns: `{', '.join(REQUIRED_COLUMNS)}`")
        st.download_button(
            "Download CSV template",
            data=export_dataframe_to_csv_bytes(empty_records_df()),
            file_name="student_records_template.csv",
            mime="text/csv",
            key="bulk_csv_template",
        )

        upload_version = st.session_state.get("bulk_upload_version", 0)
        uploaded_records = st.file_uploader(
            "Choose a CSV file of student records",
            type=["csv"],
            key=f"bulk_records_upload_{upload_version}",
            help="Use the template columns: student_id, semester, subject, marks, attendance_pct.",
        )
        if uploaded_records is not None:
            upload_df, upload_error = load_csv(uploaded_records)
            if upload_error:
                st.error(upload_error)
            elif upload_df is not None:
                st.caption(f"Preview: {len(upload_df)} record(s) found.")
                st.dataframe(upload_df.head(10), hide_index=True, width="stretch")
                if st.button("Import CSV records", type="primary", key="bulk_import_records"):
                    if _handle_submission(upload_df, base_raw, state_key, overwrite, persist):
                        st.session_state["bulk_upload_version"] = upload_version + 1
                        st.rerun()
    # ---- Manage ------------------------------------------------------
    with tab_manage:
        if manual_df.empty:
            st.info("No manually entered records yet.")
        else:
            editable = manual_df.copy()
            editable.insert(0, "remove", False)
            edited = st.data_editor(
                editable,
                hide_index=True,
                width="stretch",
                disabled=list(manual_df.columns),
                key=f"manage_editor_{len(manual_df)}",
            )
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Remove ticked rows"):
                    keep = manual_df[~edited["remove"].values].reset_index(drop=True)
                    st.session_state[state_key] = keep
                    if persist:
                        save_records(keep)
                    _clear_ai_caches()
                    st.rerun()
            with b2:
                if st.button("Clear all entered records"):
                    st.session_state[state_key] = empty_records_df()
                    if persist:
                        save_records(empty_records_df())
                    _clear_ai_caches()
                    st.rerun()
            with b3:
                st.download_button(
                    "Download entered records (CSV)",
                    data=export_dataframe_to_csv_bytes(manual_df),
                    file_name="entered_student_records.csv",
                    mime="text/csv",
                )
        st.caption("Open the Dashboard or any analysis page to see the updated statistics, risk flags and reports.")


def render_dataset_explorer(
    df: pd.DataFrame,
    cleaning_report: CleaningReport,
    dataset_name: str,
) -> None:
    """Page 2: Dataset Explorer and Data Preprocessing Summary."""
    st.subheader("Dataset Explorer & Data Cleaning Summary")
    st.caption(f"Source: **{dataset_name}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Raw Records", f"{cleaning_report.total_raw_records:,}")
    m2.metric("Valid Records Retained", f"{cleaning_report.valid_records:,}")
    m3.metric("Rejected Records", f"{cleaning_report.rejected_records:,}")
    m4.metric("Duplicates Removed", f"{cleaning_report.duplicate_records_removed:,}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Validation Checks & Rejection Counts")
        checks_df = pd.DataFrame(
            [
                {"Validation Rule": "Rows with Missing / Blank Values", "Count": cleaning_report.missing_values_rows},
                {"Validation Rule": "Invalid Marks (< 0, > 100, or non-numeric)", "Count": cleaning_report.invalid_marks_rows},
                {"Validation Rule": "Invalid Attendance (< 0, > 100, or non-numeric)", "Count": cleaning_report.invalid_attendance_rows},
                {"Validation Rule": "Invalid Semester (non-integer or < 1)", "Count": cleaning_report.invalid_semester_rows},
                {"Validation Rule": "Duplicate Student-Semester-Subject Rows", "Count": cleaning_report.duplicate_records_removed},
            ]
        )
        st.dataframe(checks_df, hide_index=True, width="stretch")

    with c2:
        st.markdown("#### Standardized Data Types")
        dtype_df = pd.DataFrame(
            [
                {"Column": col, "Converted Dtype": dtype}
                for col, dtype in cleaning_report.dtype_conversions.items()
            ]
        )
        st.dataframe(dtype_df, hide_index=True, width="stretch")

    if not cleaning_report.rejected_rows_df.empty:
        with st.expander(
            f"Inspect Rejected Records ({len(cleaning_report.rejected_rows_df)} rows)",
            expanded=True,
        ):
            st.warning(
                "Invalid records are never silently replaced with invented values. "
                "The rejected rows below were excluded from statistical calculations:"
            )
            st.dataframe(cleaning_report.rejected_rows_df, hide_index=True, width="stretch")
    else:
        st.success("All records passed validation checks with zero missing, out-of-range, or duplicate rows.")

    st.markdown("---")
    st.markdown("#### Browse Cleaned Dataset")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        search_sid = st.text_input("Search Student ID", placeholder="e.g. STU001")
    with f2:
        sem_opts = sorted(df["semester"].unique().tolist())
        sel_sems = st.multiselect("Semester", sem_opts, default=sem_opts, key="exp_sem")
    with f3:
        subj_opts = sorted(df["subject"].unique().tolist())
        sel_subjs = st.multiselect("Subject", subj_opts, default=subj_opts, key="exp_subj")
    with f4:
        marks_range = st.slider("Marks Range", 0, 100, (0, 100))

    view_df = df[
        df["semester"].isin(sel_sems)
        & df["subject"].isin(sel_subjs)
        & (df["marks"] >= marks_range[0])
        & (df["marks"] <= marks_range[1])
    ]
    if search_sid.strip():
        view_df = view_df[view_df["student_id"].str.contains(search_sid.strip(), case=False, na=False)]

    st.write(f"Displaying **{len(view_df):,}** of **{len(df):,}** valid records:")
    st.dataframe(view_df, hide_index=True, width="stretch")

    st.download_button(
        label="Download Cleaned Dataset (CSV)",
        data=export_dataframe_to_csv_bytes(df),
        file_name="cleaned_student_performance.csv",
        mime="text/csv",
    )


def render_mathematical_analysis(stats: Dict[str, Any], df: pd.DataFrame) -> None:
    """Page 3: Detailed Mathematical & Statistical Analysis."""
    st.subheader("Mathematical & Statistical Analysis")
    st.caption("All calculations are executed dynamically in Python using NumPy, Pandas, and SciPy.")

    # Section A: Mean
    st.markdown("### A. Arithmetic Mean")
    st.latex(r"\text{Mean } (\mu) = \frac{\sum_{i=1}^{N} x_i}{N}")
    a1, a2, a3 = st.columns(3)
    a1.metric("Overall Mean Marks", f"{stats['overall_mean_marks']:.2f}")
    a2.metric("Overall Mean Attendance", f"{stats['overall_mean_attendance']:.2f}%")
    a3.metric("Total Observations (N)", f"{stats['total_records']:,}")

    tab_subj, tab_sem, tab_stu = st.tabs(
        ["Subject-Wise Means & Variance", "Semester-Wise Means", "Individual Student Averages"]
    )
    with tab_subj:
        st.dataframe(
            stats["subject_summary_df"].style.format(
                {
                    "mean_marks": "{:.2f}",
                    "population_variance": "{:.2f}",
                    "std_dev": "{:.2f}",
                    "min_marks": "{:.1f}",
                    "median_marks": "{:.1f}",
                    "max_marks": "{:.1f}",
                    "mean_attendance": "{:.2f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    with tab_sem:
        st.dataframe(
            stats["semester_summary_df"].style.format(
                {
                    "mean_marks": "{:.2f}",
                    "population_variance": "{:.2f}",
                    "std_dev": "{:.2f}",
                    "mean_attendance": "{:.2f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    with tab_stu:
        st.dataframe(
            stats["student_overall_summary_df"].style.format(
                {
                    "mean_marks": "{:.2f}",
                    "population_variance": "{:.2f}",
                    "std_dev": "{:.2f}",
                    "mean_attendance": "{:.2f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.markdown("---")

    # Section B: Variance & Standard Deviation
    st.markdown("### B. Population Variance & Standard Deviation (ddof = 0)")
    st.latex(
        r"\sigma^2 = \frac{\sum_{i=1}^{N} (x_i - \mu)^2}{N}, \qquad \sigma = \sqrt{\sigma^2}"
    )
    b1, b2 = st.columns(2)
    b1.metric("Overall Population Variance (ddof=0)", f"{stats['overall_variance_marks']:.4f}")
    b2.metric("Overall Population Std Dev (ddof=0)", f"{stats['overall_std_marks']:.4f}")
    st.info(f"**Consistency Interpretation:** {stats['consistency_explanation']}")
    st.plotly_chart(plot_subject_variance_bar(stats["subject_summary_df"]), width="stretch")

    st.markdown("---")

    # Section C: Correlation Analysis
    st.markdown("### C. Pearson Correlation Analysis")
    st.latex(
        r"r = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2 \sum_{i=1}^{N} (y_i - \bar{y})^2}}"
    )
    corr_rec = stats["corr_record_level"]
    corr_stu_ov = stats["corr_student_overall"]
    corr_stu_sem = stats["corr_student_semester"]

    corr_table = pd.DataFrame(
        [
            {
                "Pair Analyzed": corr_rec.label,
                "Pearson r": round(corr_rec.coefficient, 4),
                "p-value": f"{corr_rec.p_value:.4e}",
                "N": corr_rec.sample_size,
                "Interpretation": corr_rec.interpretation,
            },
            {
                "Pair Analyzed": corr_stu_ov.label,
                "Pearson r": round(corr_stu_ov.coefficient, 4),
                "p-value": f"{corr_stu_ov.p_value:.4e}",
                "N": corr_stu_ov.sample_size,
                "Interpretation": corr_stu_ov.interpretation,
            },
            {
                "Pair Analyzed": corr_stu_sem.label,
                "Pearson r": round(corr_stu_sem.coefficient, 4),
                "p-value": f"{corr_stu_sem.p_value:.4e}",
                "N": corr_stu_sem.sample_size,
                "Interpretation": corr_stu_sem.interpretation,
            },
        ]
    )
    st.dataframe(corr_table, hide_index=True, width="stretch")
    st.warning(f"**Important Statistical Note:** {CAUSATION_DISCLAIMER}")
    st.plotly_chart(plot_attendance_vs_marks_scatter(df), width="stretch")

    st.markdown("---")

    # Section D: Linear Trend Analysis
    st.markdown("### D. Simple Linear Regression Trend Across Semesters")
    st.latex(r"y = m x + c")
    trend = stats["linear_trend"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Slope (m)", f"{trend.slope:+.4f} marks/sem")
    d2.metric("Intercept (c)", f"{trend.intercept:.4f}")
    d3.metric("R-Squared (R²)", f"{trend.r_squared:.4f}")
    d4.metric("Trajectory", trend.trend_direction)

    st.success(f"**Trend Explanation:** {trend.explanation}")
    st.caption(REGRESSION_ESTIMATE_DISCLAIMER)

    tc1, tc2 = st.columns([1, 1.5])
    with tc1:
        trend_df = trend.to_dataframe()
        st.dataframe(
            trend_df.style.format(
                {
                    "actual_avg_marks": "{:.2f}",
                    "estimated_trend_marks": "{:.2f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    with tc2:
        st.plotly_chart(plot_regression_trend(trend), width="stretch")


def render_student_analysis(df: pd.DataFrame, risk_df: pd.DataFrame) -> None:
    """Page 4: Strictly Isolated Individual Student Performance Analysis."""
    st.subheader("Individual Student Performance Analysis")
    st.caption("Select or search a single Student ID to inspect strictly isolated academic metrics.")

    student_ids = sorted(df["student_id"].unique().tolist())
    col_sel, col_search = st.columns([1.2, 1.2])
    with col_search:
        typed_id = st.text_input("Quick Search Student ID", placeholder="Type e.g. STU053").strip().upper()
    with col_sel:
        default_idx = student_ids.index(typed_id) if typed_id in student_ids else 0
        selected_sid = st.selectbox("Select Student ID", student_ids, index=default_idx)

    if typed_id and typed_id not in student_ids:
        st.warning(f"Student ID '{typed_id}' was not found in the active dataset. Showing '{selected_sid}'.")

    profile = compute_student_profile(df, selected_sid)
    if profile is None:
        st.error(f"No records found for Student ID '{selected_sid}'.")
        return

    student_risk_df = risk_df[risk_df["student_id"] == selected_sid].sort_values("semester")
    latest_risk = (
        str(student_risk_df.iloc[-1]["risk_category"])
        if not student_risk_df.empty
        else RISK_NONE
    )
    trend = profile["trend"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            _kpi_card(
                "Overall Average Marks",
                f"{profile['overall_mean_marks']:.2f}",
                f"Pop. SD: {profile['overall_std_marks']:.2f}",
                accent="accent-green" if profile["overall_mean_marks"] >= 60 else "accent-orange",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            _kpi_card(
                "Mean Attendance",
                f"{profile['overall_mean_attendance']:.1f}%",
                "Threshold: 75.0%",
                accent="accent-green" if profile["overall_mean_attendance"] >= 75 else "accent-orange",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            _kpi_card(
                "Strongest Subject",
                profile["strongest_subject"],
                f"Mean: {profile['strongest_subject_marks']:.2f} / 100",
                accent="accent-blue",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            _kpi_card(
                "Needs Improvement",
                profile["weakest_subject"],
                f"Mean: {profile['weakest_subject_marks']:.2f} / 100",
                accent="accent-red" if profile["weakest_subject_marks"] < 40 else "accent-orange",
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        f"<div style='margin-top:0.85rem; margin-bottom:0.85rem;'>"
        f"<b>Latest Semester Risk Status ({selected_sid}):</b> {_risk_badge_html(latest_risk)} &nbsp;|&nbsp; "
        f"<b>Performance Trend:</b> {trend.trend_direction} (slope = {trend.slope:+.2f} marks/sem)"
        f"</div>",
        unsafe_allow_html=True,
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(plot_student_subject_bar(profile["subject_summary_df"], selected_sid), width="stretch")
    with ch2:
        st.plotly_chart(
            plot_student_semester_trend(profile["semester_summary_df"], trend, selected_sid),
            width="stretch",
        )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Subject-Wise Summary")
        st.dataframe(
            profile["subject_summary_df"].style.format(
                {"mean_marks": "{:.2f}", "min_marks": "{:.1f}", "max_marks": "{:.1f}"}
            ),
            hide_index=True,
            width="stretch",
        )
    with t2:
        st.markdown("#### Semester-Wise Risk Evaluation")
        st.dataframe(
            student_risk_df[
                ["semester", "average_marks", "attendance_pct", "risk_category", "reason"]
            ].style.format({"average_marks": "{:.2f}", "attendance_pct": "{:.1f}%"}),
            hide_index=True,
            width="stretch",
        )

    with st.expander(f"All Recorded Subject Entries for {selected_sid}"):
        st.dataframe(profile["raw_records"], hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown(f"#### Student-Specific Analytical Summary & Recommendations ({selected_sid})")

    student_cache_key = f"student_ai_{selected_sid}"
    btn_col, dl_col = st.columns([1, 1])
    with btn_col:
        gen_ai_clicked = st.button(f"Generate Gemini AI Summary for {selected_sid}", type="primary")

    if gen_ai_clicked:
        with st.spinner(f"Generating insights for {selected_sid}..."):
            st.session_state[student_cache_key] = generate_student_ai_insights(profile, student_risk_df)
    elif student_cache_key not in st.session_state:
        st.session_state[student_cache_key] = generate_student_ai_insights(
            profile, student_risk_df, api_key=""
        )

    student_ai_result: AIAnalysisResult = st.session_state[student_cache_key]
    _render_ai_result_cards(student_ai_result)

    with dl_col:
        pdf_bytes = generate_student_pdf_report(profile, student_risk_df, student_ai_result)
        st.download_button(
            label=f"Download {selected_sid} PDF Report",
            data=pdf_bytes,
            file_name=f"student_report_{selected_sid}.pdf",
            mime="application/pdf",
        )


def render_risk_identification(risk_df: pd.DataFrame, risk_summary: Dict[str, Any]) -> None:
    """Page 5: At-Risk Student Identification with filters and visual indicators."""
    st.subheader("At-Risk Student Identification System")
    st.info(
        f"**Threshold Rules:** Average Marks < **{MARKS_RISK_THRESHOLD:.0f}** (Critical Academic Risk) | "
        f"Attendance < **{ATTENDANCE_RISK_THRESHOLD:.0f}%** (Attendance Risk) | "
        f"**Both** (High-Priority Risk) | **Neither** (No Current Risk Flag).  \n"
        f"*{RISK_DISCLAIMER}*"
    )

    cats = risk_summary["category_counts"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            _kpi_card("High-Priority Risk", str(cats[RISK_HIGH_PRIORITY]), "Marks < 40 & Att < 75%", "accent-red"),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            _kpi_card("Critical Academic Risk", str(cats[RISK_CRITICAL_ACADEMIC]), "Marks < 40 only", "accent-red"),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            _kpi_card("Attendance Risk", str(cats[RISK_ATTENDANCE]), "Attendance < 75% only", "accent-orange"),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            _kpi_card("No Current Risk Flag", str(cats[RISK_NONE]), "Meets both benchmarks", "accent-green"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    f1, f2, f3 = st.columns([1.4, 1, 1.2])
    with f1:
        filter_options = [
            "All students",
            RISK_HIGH_PRIORITY,
            RISK_CRITICAL_ACADEMIC,
            RISK_ATTENDANCE,
            RISK_NONE,
        ]
        sel_risk = st.selectbox("Filter by Risk Category", filter_options)
    with f2:
        sem_list = ["All"] + [str(s) for s in sorted(risk_df["semester"].unique().tolist())]
        sel_sem = st.selectbox("Filter by Semester", sem_list)
    with f3:
        search_id = st.text_input("Search Student ID", placeholder="e.g. STU110", key="risk_search")

    filtered = risk_df.copy()
    if sel_risk != "All students":
        filtered = filtered[filtered["risk_category"] == sel_risk]
    if sel_sem != "All":
        filtered = filtered[filtered["semester"] == int(sel_sem)]
    if search_id.strip():
        filtered = filtered[filtered["student_id"].str.contains(search_id.strip(), case=False, na=False)]

    st.write(f"Showing **{len(filtered)}** student-semester records:")

    def _style_risk_col(val: str) -> str:
        if val == RISK_HIGH_PRIORITY:
            return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
        if val == RISK_CRITICAL_ACADEMIC:
            return "background-color: #FEF2F2; color: #DC2626; font-weight: 700;"
        if val == RISK_ATTENDANCE:
            return "background-color: #FFEDD5; color: #C2410C; font-weight: 700;"
        return "background-color: #DCFCE7; color: #166534; font-weight: 600;"

    styled_df = (
        filtered.style.map(_style_risk_col, subset=["risk_category"])
        .format({"average_marks": "{:.2f}", "attendance_pct": "{:.1f}%"})
    )
    st.dataframe(styled_df, hide_index=True, width="stretch")

    st.download_button(
        label="Download At-Risk Student List (CSV)",
        data=export_at_risk_csv_bytes(risk_df),
        file_name="at_risk_students.csv",
        mime="text/csv",
    )


def render_ai_insights_page(
    df: pd.DataFrame,
    stats: Dict[str, Any],
    risk_df: pd.DataFrame,
    risk_summary: Dict[str, Any],
    dataset_signature: str,
) -> None:
    """Page 6: AI Insights and Recommendations (Google Gemini + Python Fallback)."""
    st.subheader("AI Insights and Recommendations")
    st.caption(
        "Generates structured JSON summaries using Google Gemini API from calculated "
        "statistics (never sending unnecessary raw dataset dumps). Automatically falls back "
        "to a deterministic Python analytical summary if the API key is missing or unavailable."
    )

    api_key = get_gemini_api_key()
    if api_key:
        st.success("Gemini API Key detected in `.env`. Live AI generation is enabled.")
    else:
        st.warning(
            "No valid `GEMINI_API_KEY` found in `.env`. The application will use the "
            "Python analytical fallback and never pretend an AI response was generated."
        )

    tab_overall, tab_student = st.tabs(["Overall Cohort Insights", "Individual Student Insights"])

    with tab_overall:
        if st.button("Generate / Refresh Overall Insights", type="primary"):
            with st.spinner("Analyzing cohort statistics..."):
                overall_ai = _get_or_compute_overall_ai(
                    stats, risk_summary, dataset_signature, force_gemini=True
                )
        else:
            overall_ai = _get_or_compute_overall_ai(
                stats, risk_summary, dataset_signature, force_gemini=False
            )
        _render_ai_result_cards(overall_ai)

    with tab_student:
        student_ids = sorted(df["student_id"].unique().tolist())
        chosen_sid = st.selectbox("Choose Student ID for AI Advisory", student_ids, key="ai_stu_select")
        profile = compute_student_profile(df, chosen_sid)
        stu_risk = risk_df[risk_df["student_id"] == chosen_sid].sort_values("semester")
        if profile is not None:
            cache_k = f"ai_page_student_{chosen_sid}"
            if st.button(f"Generate Insights for {chosen_sid}", type="primary", key="ai_stu_btn"):
                with st.spinner(f"Analyzing {chosen_sid}..."):
                    st.session_state[cache_k] = generate_student_ai_insights(profile, stu_risk)
            elif cache_k not in st.session_state:
                st.session_state[cache_k] = generate_student_ai_insights(
                    profile, stu_risk, api_key=api_key or ""
                )
            _render_ai_result_cards(st.session_state[cache_k])


def render_download_reports(
    df: pd.DataFrame,
    cleaning_report: CleaningReport,
    stats: Dict[str, Any],
    risk_df: pd.DataFrame,
    risk_summary: Dict[str, Any],
    dataset_signature: str,
) -> None:
    """Page 7: Downloadable CSV, JSON, and PDF Reports."""
    st.subheader("Download Analytical Reports")
    st.caption("Export cleaned datasets, at-risk student lists, structured JSON insights, and PDF reports.")

    overall_ai = _get_or_compute_overall_ai(stats, risk_summary, dataset_signature, force_gemini=False)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 1. Cleaned Dataset (CSV)")
        st.write(f"Exports all **{len(df):,}** validated records with standardized numeric types.")
        st.download_button(
            label="Download Cleaned Dataset CSV",
            data=export_dataframe_to_csv_bytes(df),
            file_name="cleaned_student_performance.csv",
            mime="text/csv",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 2. At-Risk Student List (CSV)")
        at_risk_count = risk_summary["at_risk_records_count"]
        st.write(f"Exports **{at_risk_count}** flagged student-semester records with reasons and recommended actions.")
        st.download_button(
            label="Download At-Risk Students CSV",
            data=export_at_risk_csv_bytes(risk_df),
            file_name="at_risk_students.csv",
            mime="text/csv",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 3. AI / Analytical Summary (JSON)")
        st.write(f"Current source: **{overall_ai.source_label}**")
        st.download_button(
            label="Download Structured Summary JSON",
            data=export_json_summary_bytes(overall_ai),
            file_name="analytical_summary.json",
            mime="application/json",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 4. Overall Analytical Report (PDF)")
        st.write(
            "Includes project title, date, dataset overview, mathematical formulas, "
            "calculated results, Matplotlib charts, risk breakdown, and recommendations."
        )
        overall_pdf_bytes = generate_overall_pdf_report(
            df, cleaning_report, stats, risk_df, risk_summary, overall_ai
        )
        st.download_button(
            label="Download Overall Analytical Report PDF",
            data=overall_pdf_bytes,
            file_name="overall_student_performance_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 5. Individual Student Report (PDF)")
        student_ids = sorted(df["student_id"].unique().tolist())
        pdf_sid = st.selectbox("Select Student ID for PDF Report", student_ids, key="dl_stu_select")
        profile = compute_student_profile(df, pdf_sid)
        stu_risk = risk_df[risk_df["student_id"] == pdf_sid].sort_values("semester")
        if profile is not None:
            stu_ai = st.session_state.get(f"student_ai_{pdf_sid}")
            if stu_ai is None:
                stu_ai = generate_student_ai_insights(profile, stu_risk, api_key="")
            stu_pdf_bytes = generate_student_pdf_report(profile, stu_risk, stu_ai)
            st.download_button(
                label=f"Download PDF Report for {pdf_sid}",
                data=stu_pdf_bytes,
                file_name=f"student_report_{pdf_sid}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    """Main entry point for the Streamlit web application."""
    st.set_page_config(
        page_title="AI-Powered Student Performance Analytics (PS2)",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    # Header Banner
    st.markdown(
        """
        <div class="header-banner">
            <h1>AI-Powered Student Performance Analytics</h1>
            <p>Problem Statement PS2 &bull; Statistical Analysis, Early-Warning Risk Detection &amp; Gemini AI Advisory</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Navigation & Dataset Upload
    with st.sidebar:
        st.markdown("### Navigation")
        selected_page = st.radio("Go to Page", PAGES, label_visibility="collapsed")

        st.markdown("---")
        st.markdown("### Dataset Source")
        mode = st.radio("Dataset mode", [MODE_EXISTING, MODE_NEW], label_visibility="collapsed")
        uploaded_file = None
        if mode == MODE_EXISTING:
            uploaded_file = st.file_uploader(
                "Upload Custom CSV (optional)",
                type=["csv"],
                help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
            )
            if uploaded_file is None:
                st.caption("Using default dataset: `PS2_synthetic_student_performance.csv`")
        else:
            st.caption("Dataset is built from records entered on the **Student Data Entry** page.")

        gemini_key_present = get_gemini_api_key() is not None
        st.markdown("---")
        st.markdown("### Gemini AI Status")
        if gemini_key_present:
            st.success("API Key Configured (.env)")
        else:
            st.info("Fallback Mode (No API Key)")

    # Load base data, merge manually entered rows, then validate and clean
    state_key = _entry_state_key(mode, uploaded_file)
    _ensure_entry_state(state_key)
    manual_df = st.session_state[state_key]
    if mode == MODE_NEW:
        base_raw, base_err, base_name = None, None, "New Dataset (manual entry)"
    else:
        base_raw, base_err, base_name = _load_base_raw(uploaded_file)

    if selected_page == "Student Data Entry":
        render_data_entry(
            mode, state_key, base_raw, base_err, base_name,
            persist=(mode == MODE_EXISTING and uploaded_file is None),
        )
        return

    df, cleaning_report, load_error, dataset_name = _build_active_dataset(
        mode, base_raw, base_err, base_name, manual_df
    )

    if load_error is not None or df is None or cleaning_report is None:
        if mode == MODE_NEW and manual_df.empty:
            st.info(load_error)
            return
        st.error(f"**Dataset Error:** {load_error}")
        st.markdown(
            f"""
            **How to resolve:**
            1. Ensure `PS2_synthetic_student_performance.csv` exists inside the `data/` folder, **or**
            2. Upload a valid UTF-8 CSV file using the **Upload Custom CSV** control in the left sidebar.
            3. Verify the CSV contains the exact required columns:
               `{', '.join(REQUIRED_COLUMNS)}`
            """
        )
        return

    # Global Dashboard Filters in Sidebar
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Dashboard Filters")
        all_semesters = sorted(df["semester"].unique().tolist())
        all_subjects = sorted(df["subject"].unique().tolist())
        sel_semesters = st.multiselect(
            "Semesters",
            options=all_semesters,
            default=all_semesters,
            format_func=lambda s: f"Semester {s}",
        )
        sel_subjects = st.multiselect(
            "Subjects",
            options=all_subjects,
            default=all_subjects,
        )

    filtered_df = df[
        df["semester"].isin(sel_semesters) & df["subject"].isin(sel_subjects)
    ].copy()

    # Compute full statistics & risk tables
    full_stats = compute_full_statistics(df)
    full_risk_df = identify_at_risk_students(df)
    full_risk_summary = summarize_risk_metrics(full_risk_df)

    if filtered_df.empty:
        filtered_stats = compute_full_statistics(filtered_df)
        filtered_risk_df = identify_at_risk_students(filtered_df)
        filtered_risk_summary = summarize_risk_metrics(filtered_risk_df)
    else:
        filtered_stats = compute_full_statistics(filtered_df)
        filtered_risk_df = identify_at_risk_students(filtered_df)
        filtered_risk_summary = summarize_risk_metrics(filtered_risk_df)

    dataset_signature = f"{dataset_name}:{len(df)}:{df['marks'].sum():.2f}"

    if selected_page == "Home / Dashboard":
        if filtered_df.empty:
            st.warning("No records match the current sidebar filters. Please select at least one semester and subject.")
        else:
            render_home_dashboard(
                filtered_df, filtered_stats, filtered_risk_df, filtered_risk_summary, dataset_name
            )
    elif selected_page == "Dataset Explorer":
        render_dataset_explorer(df, cleaning_report, dataset_name)
    elif selected_page == "Mathematical Analysis":
        if filtered_df.empty:
            st.warning("No records match the current sidebar filters. Please select at least one semester and subject.")
        else:
            render_mathematical_analysis(filtered_stats, filtered_df)
    elif selected_page == "Student Performance Analysis":
        render_student_analysis(df, full_risk_df)
    elif selected_page == "At-Risk Student Identification":
        render_risk_identification(full_risk_df, full_risk_summary)
    elif selected_page == "AI Insights and Recommendations":
        render_ai_insights_page(df, full_stats, full_risk_df, full_risk_summary, dataset_signature)
    elif selected_page == "Download Reports":
        render_download_reports(df, cleaning_report, full_stats, full_risk_df, full_risk_summary, dataset_signature)


if __name__ == "__main__":
    main()

