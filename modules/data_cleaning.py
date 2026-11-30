"""Data validation and cleaning module for Student Performance Analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import pandas as pd

from modules.data_loader import REQUIRED_COLUMNS


@dataclass
class CleaningReport:
    """Structured summary of the data-cleaning pipeline."""

    total_raw_records: int
    valid_records: int
    rejected_records: int
    missing_values_rows: int
    missing_values_by_column: Dict[str, int] = field(default_factory=dict)
    duplicate_records_removed: int = 0
    invalid_marks_rows: int = 0
    invalid_attendance_rows: int = 0
    invalid_semester_rows: int = 0
    invalid_text_rows: int = 0
    dtype_conversions: Dict[str, str] = field(default_factory=dict)
    rejected_rows_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable dictionary representation (without DataFrames)."""
        return {
            "total_raw_records": self.total_raw_records,
            "valid_records": self.valid_records,
            "rejected_records": self.rejected_records,
            "missing_values_rows": self.missing_values_rows,
            "missing_values_by_column": self.missing_values_by_column,
            "duplicate_records_removed": self.duplicate_records_removed,
            "invalid_marks_rows": self.invalid_marks_rows,
            "invalid_attendance_rows": self.invalid_attendance_rows,
            "invalid_semester_rows": self.invalid_semester_rows,
            "invalid_text_rows": self.invalid_text_rows,
            "dtype_conversions": self.dtype_conversions,
        }


def clean_student_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Validate and clean raw student performance records.

    Never silently replaces invalid or missing values with invented values.
    Invalid, missing, out-of-range, or duplicate records are safely rejected
    and documented in the returned CleaningReport.
    """
    if df is None or df.empty:
        empty_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        return empty_df, CleaningReport(
            total_raw_records=0,
            valid_records=0,
            rejected_records=0,
            missing_values_rows=0,
            rejected_rows_df=pd.DataFrame(columns=REQUIRED_COLUMNS + ["rejection_reason"]),
        )

    working = df[REQUIRED_COLUMNS].copy()
    total_raw = len(working)

    # Trim string columns cleanly while preserving NaNs
    for col in ("student_id", "subject"):
        working[col] = working[col].apply(
            lambda x: str(x).strip() if pd.notna(x) else pd.NA
        )
        working[col] = working[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    missing_by_col = {col: int(working[col].isna().sum()) for col in REQUIRED_COLUMNS}
    missing_mask = working[REQUIRED_COLUMNS].isna().any(axis=1)

    # Convert numeric columns safely without raising exceptions
    semester_num = pd.to_numeric(working["semester"], errors="coerce")
    marks_num = pd.to_numeric(working["marks"], errors="coerce")
    attendance_num = pd.to_numeric(working["attendance_pct"], errors="coerce")

    # Validate text fields (non-empty after stripping)
    invalid_text_mask = working["student_id"].isna() | working["subject"].isna()

    # Validate semester: must be integer >= 1
    invalid_semester_mask = (
        semester_num.isna()
        | (semester_num < 1)
        | ((semester_num % 1) != 0)
    )

    # Validate marks: must be numeric in [0, 100]
    invalid_marks_mask = marks_num.isna() | (marks_num < 0) | (marks_num > 100)

    # Validate attendance_pct: must be numeric in [0, 100]
    invalid_attendance_mask = (
        attendance_num.isna() | (attendance_num < 0) | (attendance_num > 100)
    )

    # Combine structural/range validity checks before duplicate check
    invalid_value_mask = (
        missing_mask
        | invalid_text_mask
        | invalid_semester_mask
        | invalid_marks_mask
        | invalid_attendance_mask
    )

    # Identify exact duplicates and duplicate (student_id, semester, subject) keys
    # Check duplicates among rows that passed basic validation, or exact row duplicates
    normalized_for_dup = pd.DataFrame(
        {
            "student_id": working["student_id"],
            "semester": semester_num,
            "subject": working["subject"],
            "marks": marks_num,
            "attendance_pct": attendance_num,
        }
    )
    duplicate_mask = pd.Series(False, index=working.index)
    valid_candidate_idx = working.index[~invalid_value_mask]
    if len(valid_candidate_idx) > 0:
        dup_sub = normalized_for_dup.loc[valid_candidate_idx].duplicated(
            subset=["student_id", "semester", "subject"], keep="first"
        )
        duplicate_mask.loc[valid_candidate_idx] = dup_sub

    rejected_mask = invalid_value_mask | duplicate_mask

    # Build detailed rejection reasons for every rejected row
    reasons: list[str] = []
    for idx in working.index[rejected_mask]:
        row_reasons: list[str] = []
        if bool(missing_mask.loc[idx]):
            row_reasons.append("Missing value(s)")
        if bool(invalid_text_mask.loc[idx]) and not bool(missing_mask.loc[idx]):
            row_reasons.append("Invalid student_id or subject")
        if bool(invalid_semester_mask.loc[idx]):
            row_reasons.append("Invalid semester (must be integer >= 1)")
        if bool(invalid_marks_mask.loc[idx]):
            row_reasons.append("Invalid marks (must be numeric 0-100)")
        if bool(invalid_attendance_mask.loc[idx]):
            row_reasons.append("Invalid attendance_pct (must be numeric 0-100)")
        if bool(duplicate_mask.loc[idx]):
            row_reasons.append("Duplicate student-semester-subject record")
        reasons.append("; ".join(row_reasons))

    rejected_df = working.loc[rejected_mask].copy()
    rejected_df["rejection_reason"] = reasons

    # Construct cleaned DataFrame with explicit numeric types
    cleaned = pd.DataFrame(
        {
            "student_id": working.loc[~rejected_mask, "student_id"].astype(str),
            "semester": semester_num.loc[~rejected_mask].astype("int64"),
            "subject": working.loc[~rejected_mask, "subject"].astype(str),
            "marks": marks_num.loc[~rejected_mask].astype("float64"),
            "attendance_pct": attendance_num.loc[~rejected_mask].astype("float64"),
        }
    ).reset_index(drop=True)

    dtype_conversions = {
        "student_id": str(cleaned["student_id"].dtype),
        "semester": str(cleaned["semester"].dtype),
        "subject": str(cleaned["subject"].dtype),
        "marks": str(cleaned["marks"].dtype),
        "attendance_pct": str(cleaned["attendance_pct"].dtype),
    }

    report = CleaningReport(
        total_raw_records=total_raw,
        valid_records=len(cleaned),
        rejected_records=int(rejected_mask.sum()),
        missing_values_rows=int(missing_mask.sum()),
        missing_values_by_column=missing_by_col,
        duplicate_records_removed=int(duplicate_mask.sum()),
        invalid_marks_rows=int(invalid_marks_mask.sum()),
        invalid_attendance_rows=int(invalid_attendance_mask.sum()),
        invalid_semester_rows=int(invalid_semester_mask.sum()),
        invalid_text_rows=int(invalid_text_mask.sum()),
        dtype_conversions=dtype_conversions,
        rejected_rows_df=rejected_df.reset_index(drop=True),
    )

    return cleaned, report
