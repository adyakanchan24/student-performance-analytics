"""Data loading utilities for Student Performance Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Tuple, Union

import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "student_id",
    "semester",
    "subject",
    "marks",
    "attendance_pct",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "PS2_synthetic_student_performance.csv"


def load_csv(
    source: Union[str, Path, IO[bytes], IO[str]],
) -> Tuple[pd.DataFrame | None, str | None]:
    """Load a CSV dataset from a file path or uploaded file-like object.

    Returns a tuple of (DataFrame, error_message). Never fabricates or
    replaces missing data with synthetic/random data.
    """
    if source is None:
        return None, (
            "No dataset source provided. Please upload a CSV file with columns: "
            f"{', '.join(REQUIRED_COLUMNS)}."
        )

    if isinstance(source, (str, Path)):
        file_path = Path(source)
        if not file_path.exists():
            return None, (
                f"Default dataset file was not found at '{file_path}'. "
                "Please place 'PS2_synthetic_student_performance.csv' in the 'data/' "
                "folder or upload a valid CSV file using the sidebar uploader."
            )
        if not file_path.is_file():
            return None, f"Dataset path '{file_path}' is not a valid file."

    try:
        # Reset stream pointer if reading an uploaded file-like object
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return None, (
            "The CSV file is empty (no columns or data rows found). "
            f"Please upload a non-empty CSV containing columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    except pd.errors.ParserError as exc:
        return None, f"Failed to parse CSV file: {exc}"
    except UnicodeDecodeError:
        return None, (
            "Unable to decode CSV file. Please ensure the file is UTF-8 encoded."
        )
    except Exception as exc:
        return None, f"Unexpected error loading CSV dataset: {exc}"

    # Normalize surrounding whitespace on column headers for validation clarity
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return None, (
            "Incorrect column names in CSV. "
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}. "
            f"Found columns: {', '.join(df.columns.tolist())}."
        )

    if df.empty:
        return None, (
            "The CSV file contains headers but zero data rows. "
            "Please provide a dataset with at least one record."
        )

    return df, None
