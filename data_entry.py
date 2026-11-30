"""Manual student-data entry logic (framework-independent, unit-testable).

Supports two workflows used by the Streamlit app:
  1. Add records to the EXISTING dataset (default CSV or an uploaded CSV).
  2. Build a NEW dataset from scratch.

Every new record goes through the same ``clean_student_data`` validation rules as
uploaded CSV data, so invalid values are rejected (never silently "fixed").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from modules.data_cleaning import CleaningReport, clean_student_data
from modules.data_loader import DEFAULT_DATASET_PATH, REQUIRED_COLUMNS

# Records added by the user on top of the default dataset are persisted here,
# so the original CSV is never modified.
ADDED_RECORDS_PATH = Path(DEFAULT_DATASET_PATH).parent / "added_student_records.csv"

KEY_COLUMNS = ["student_id", "semester", "subject"]


@dataclass
class AddResult:
    """Outcome of validating a batch of new records."""

    added: pd.DataFrame
    rejected: pd.DataFrame
    skipped_duplicates: pd.DataFrame
    replaced_count: int = 0
    report: Optional[CleaningReport] = None
    notes: List[str] = field(default_factory=list)


def empty_records_df() -> pd.DataFrame:
    """Empty frame with the dataset's required columns."""
    return pd.DataFrame(columns=list(REQUIRED_COLUMNS))


def _record_keys(df: pd.DataFrame) -> pd.Series:
    """Normalised (student, semester, subject) key used to detect duplicates."""
    if df is None or df.empty:
        return pd.Series([], dtype=str)
    sid = df["student_id"].astype(str).str.strip().str.upper()
    sem = pd.to_numeric(df["semester"], errors="coerce").map(
        lambda v: "" if pd.isna(v) else f"{v:g}"
    )
    subj = df["subject"].astype(str).str.strip().str.casefold()
    return sid + "|" + sem + "|" + subj


def canonicalize_subjects(subjects: pd.Series, known_subjects: Iterable[str]) -> pd.Series:
    """Trim subjects and reuse the existing spelling/case when it matches ignoring case."""
    canon = {str(s).strip().casefold(): str(s).strip() for s in known_subjects}
    return subjects.astype(str).str.strip().map(lambda s: canon.get(s.casefold(), s))


def prepare_new_records(
    new_rows: pd.DataFrame,
    base_raw: Optional[pd.DataFrame],
    existing_manual: pd.DataFrame,
    overwrite: bool = False,
) -> AddResult:
    """Validate new rows with the project's cleaning rules and split out duplicates."""
    cols = list(REQUIRED_COLUMNS)
    rows = new_rows.copy()
    for col in cols:
        if col not in rows.columns:
            rows[col] = None
    rows = rows[cols]
    rows = rows.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").reset_index(drop=True)

    empty = empty_records_df()
    if rows.empty:
        return AddResult(empty, empty, empty, notes=["No data was entered."])

    # Normalise identifiers before validation.
    rows["student_id"] = rows["student_id"].astype("string").str.strip().str.upper()
    known = []
    if base_raw is not None and "subject" in base_raw.columns:
        known += base_raw["subject"].dropna().astype(str).tolist()
    if existing_manual is not None and not existing_manual.empty:
        known += existing_manual["subject"].dropna().astype(str).tolist()
    mask = rows["subject"].notna()
    rows.loc[mask, "subject"] = canonicalize_subjects(rows.loc[mask, "subject"], set(known))

    cleaned, report = clean_student_data(rows)
    rejected = report.rejected_rows_df if report is not None else empty
    keep_cols = [c for c in cols if c in cleaned.columns]
    cleaned = cleaned[keep_cols].reset_index(drop=True)
    if cleaned.empty:
        return AddResult(empty, rejected, empty, report=report)

    existing_keys = set(_record_keys(base_raw)) if base_raw is not None else set()
    if existing_manual is not None and not existing_manual.empty:
        existing_keys |= set(_record_keys(existing_manual))
    is_dup = _record_keys(cleaned).isin(existing_keys)

    if overwrite:
        return AddResult(cleaned, rejected, empty, replaced_count=int(is_dup.sum()), report=report)
    return AddResult(cleaned[~is_dup].reset_index(drop=True), rejected,
                     cleaned[is_dup].reset_index(drop=True), report=report)


def merge_manual_records(existing_manual: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """Append ``added`` to the manual list; a matching key is replaced by the newer row."""
    if existing_manual is None or existing_manual.empty:
        return added.reset_index(drop=True).copy()
    keep = ~_record_keys(existing_manual).isin(set(_record_keys(added)))
    return pd.concat([existing_manual[keep], added], ignore_index=True)


def compose_dataset(base_raw: pd.DataFrame, manual: pd.DataFrame) -> pd.DataFrame:
    """Base dataset + manual rows (manual rows override base rows with the same key)."""
    if manual is None or manual.empty:
        return base_raw
    keep = ~_record_keys(base_raw).isin(set(_record_keys(manual)))
    return pd.concat([base_raw[keep.values], manual], ignore_index=True)


def build_quick_entry_template(subjects: Iterable[str], blank_rows: int = 5) -> pd.DataFrame:
    """Table for entering one student's subjects for one semester."""
    value_cols = [c for c in REQUIRED_COLUMNS if c not in ("student_id", "semester")]
    subjects = list(subjects)
    n = len(subjects) if subjects else blank_rows
    data = {c: [None] * n for c in value_cols}
    if subjects:
        data["subject"] = subjects
    return pd.DataFrame(data)


def quick_entry_to_rows(table: pd.DataFrame, student_id: str, semester: int) -> pd.DataFrame:
    """Turn the quick-entry table into full records (skips lines with no values typed)."""
    value_cols = [c for c in table.columns if c != "subject"]
    t = table.copy()
    if value_cols:
        t = t.dropna(subset=value_cols, how="all")
    t = t[t["subject"].notna()] if "subject" in t.columns else t
    t.insert(0, "student_id", student_id)
    t.insert(1, "semester", semester)
    return t.reset_index(drop=True)


def rejection_summary(report: Optional[CleaningReport]) -> str:
    """One-line human-readable reason summary from a CleaningReport."""
    if report is None:
        return ""
    parts = []
    for label, n in [
        ("missing values", report.missing_values_rows),
        ("invalid marks", report.invalid_marks_rows),
        ("invalid attendance", report.invalid_attendance_rows),
        ("invalid semester", report.invalid_semester_rows),
        ("duplicate rows in the batch", report.duplicate_records_removed),
    ]:
        if n:
            parts.append(f"{n} with {label}")
    return ", ".join(parts)


# ---- persistence (default dataset only) -----------------------------------

def load_saved_records() -> pd.DataFrame:
    if ADDED_RECORDS_PATH.exists():
        try:
            return pd.read_csv(ADDED_RECORDS_PATH)
        except Exception:
            return empty_records_df()
    return empty_records_df()


def save_records(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        if ADDED_RECORDS_PATH.exists():
            ADDED_RECORDS_PATH.unlink()
        return
    ADDED_RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ADDED_RECORDS_PATH, index=False)
