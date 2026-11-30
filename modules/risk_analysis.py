"""Academic risk identification module for Student Performance Analytics."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

from modules.mathematical_analysis import calculate_mean

MARKS_RISK_THRESHOLD = 40.0
ATTENDANCE_RISK_THRESHOLD = 75.0

RISK_HIGH_PRIORITY = "High-Priority Risk"
RISK_CRITICAL_ACADEMIC = "Critical Academic Risk"
RISK_ATTENDANCE = "Attendance Risk"
RISK_NONE = "No Current Risk Flag"

RISK_CATEGORIES_ORDER = [
    RISK_HIGH_PRIORITY,
    RISK_CRITICAL_ACADEMIC,
    RISK_ATTENDANCE,
    RISK_NONE,
]

RISK_DISCLAIMER = (
    "These risk flags are analytical early-warning indicators based on quantitative "
    "thresholds, not definitive judgments about a student's abilities."
)


def classify_student_semester_risk(
    avg_marks: float,
    attendance_pct: float,
    marks_threshold: float = MARKS_RISK_THRESHOLD,
    attendance_threshold: float = ATTENDANCE_RISK_THRESHOLD,
) -> Tuple[str, str, str]:
    """Classify a student's semester record into a risk category.

    Returns (risk_category, reason, recommended_action).
    """
    low_marks = avg_marks < marks_threshold
    low_attendance = attendance_pct < attendance_threshold

    if low_marks and low_attendance:
        return (
            RISK_HIGH_PRIORITY,
            (
                f"Average marks ({avg_marks:.2f}) < {marks_threshold:.0f} AND "
                f"attendance ({attendance_pct:.1f}%) < {attendance_threshold:.0f}%."
            ),
            (
                "Immediate faculty advisor intervention: schedule 1-on-1 academic "
                "counseling, assign remedial tutoring, and implement an attendance "
                "recovery plan."
            ),
        )
    if low_marks:
        return (
            RISK_CRITICAL_ACADEMIC,
            (
                f"Average marks ({avg_marks:.2f}) < {marks_threshold:.0f} "
                f"(attendance {attendance_pct:.1f}% is adequate)."
            ),
            (
                "Arrange targeted subject tutoring, review assessment gaps, and "
                "provide structured practice assignments."
            ),
        )
    if low_attendance:
        return (
            RISK_ATTENDANCE,
            (
                f"Attendance ({attendance_pct:.1f}%) < {attendance_threshold:.0f}% "
                f"(average marks {avg_marks:.2f} >= {marks_threshold:.0f})."
            ),
            (
                "Issue early attendance alert, check for barriers to class "
                "participation, and monitor weekly attendance."
            ),
        )
    return (
        RISK_NONE,
        (
            f"Average marks ({avg_marks:.2f} >= {marks_threshold:.0f}) and "
            f"attendance ({attendance_pct:.1f}% >= {attendance_threshold:.0f}%)."
        ),
        "Continue current study routine and regular academic progress.",
    )


def identify_at_risk_students(
    df: pd.DataFrame,
    marks_threshold: float = MARKS_RISK_THRESHOLD,
    attendance_threshold: float = ATTENDANCE_RISK_THRESHOLD,
) -> pd.DataFrame:
    """Compute academic risk status for every student in every semester."""
    columns = [
        "student_id",
        "semester",
        "average_marks",
        "attendance_pct",
        "risk_category",
        "reason",
        "recommended_action",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for (student_id, semester), grp in df.groupby(["student_id", "semester"], sort=True):
        avg_marks = calculate_mean(grp["marks"])
        avg_attendance = calculate_mean(grp["attendance_pct"])
        category, reason, action = classify_student_semester_risk(
            avg_marks,
            avg_attendance,
            marks_threshold=marks_threshold,
            attendance_threshold=attendance_threshold,
        )
        rows.append(
            {
                "student_id": str(student_id),
                "semester": int(semester),
                "average_marks": round(avg_marks, 2),
                "attendance_pct": round(avg_attendance, 2),
                "risk_category": category,
                "reason": reason,
                "recommended_action": action,
            }
        )

    risk_df = pd.DataFrame(rows, columns=columns)
    risk_df = risk_df.sort_values(["semester", "student_id"]).reset_index(drop=True)
    return risk_df


def summarize_risk_metrics(risk_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize semester-level and unique-student-level risk counts."""
    if risk_df is None or risk_df.empty:
        return {
            "total_student_semester_records": 0,
            "at_risk_records_count": 0,
            "unique_students_total": 0,
            "unique_students_ever_at_risk": 0,
            "unique_students_latest_at_risk": 0,
            "latest_semester": None,
            "category_counts": {cat: 0 for cat in RISK_CATEGORIES_ORDER},
            "unique_student_latest_category_counts": {cat: 0 for cat in RISK_CATEGORIES_ORDER},
            "disclaimer": RISK_DISCLAIMER,
        }

    at_risk_mask = risk_df["risk_category"] != RISK_NONE
    latest_sem = int(risk_df["semester"].max())
    latest_df = risk_df[risk_df["semester"] == latest_sem]
    latest_at_risk_mask = latest_df["risk_category"] != RISK_NONE

    category_counts = {
        cat: int((risk_df["risk_category"] == cat).sum())
        for cat in RISK_CATEGORIES_ORDER
    }
    latest_category_counts = {
        cat: int((latest_df["risk_category"] == cat).sum())
        for cat in RISK_CATEGORIES_ORDER
    }

    return {
        "total_student_semester_records": int(len(risk_df)),
        "at_risk_records_count": int(at_risk_mask.sum()),
        "unique_students_total": int(risk_df["student_id"].nunique()),
        "unique_students_ever_at_risk": int(
            risk_df.loc[at_risk_mask, "student_id"].nunique()
        ),
        "unique_students_latest_at_risk": int(
            latest_df.loc[latest_at_risk_mask, "student_id"].nunique()
        ),
        "latest_semester": latest_sem,
        "category_counts": category_counts,
        "unique_student_latest_category_counts": latest_category_counts,
        "disclaimer": RISK_DISCLAIMER,
    }
