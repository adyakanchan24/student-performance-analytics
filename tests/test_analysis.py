"""Comprehensive pytest validation suite covering all 15 required test cases."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ai_analysis import (
    REQUIRED_AI_JSON_KEYS,
    generate_overall_ai_insights,
    parse_and_validate_ai_json,
)
from modules.data_cleaning import clean_student_data
from modules.data_loader import DEFAULT_DATASET_PATH, load_csv
from modules.mathematical_analysis import (
    calculate_linear_trend,
    calculate_mean,
    calculate_pearson_correlation,
    calculate_population_variance,
    compute_full_statistics,
)
from modules.report_generator import (
    export_at_risk_csv_bytes,
    export_dataframe_to_csv_bytes,
    export_json_summary_bytes,
    generate_overall_pdf_report,
    generate_student_pdf_report,
)
from modules.risk_analysis import (
    RISK_ATTENDANCE,
    RISK_CRITICAL_ACADEMIC,
    RISK_HIGH_PRIORITY,
    RISK_NONE,
    classify_student_semester_risk,
    identify_at_risk_students,
    summarize_risk_metrics,
)


def _sample_clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"student_id": "S1", "semester": 1, "subject": "Mathematics", "marks": 30.0, "attendance_pct": 60.0},
            {"student_id": "S1", "semester": 1, "subject": "Statistics", "marks": 35.0, "attendance_pct": 60.0},
            {"student_id": "S1", "semester": 2, "subject": "Mathematics", "marks": 50.0, "attendance_pct": 80.0},
            {"student_id": "S1", "semester": 2, "subject": "Statistics", "marks": 60.0, "attendance_pct": 80.0},
            {"student_id": "S2", "semester": 1, "subject": "Mathematics", "marks": 80.0, "attendance_pct": 90.0},
            {"student_id": "S2", "semester": 1, "subject": "Statistics", "marks": 90.0, "attendance_pct": 90.0},
            {"student_id": "S2", "semester": 2, "subject": "Mathematics", "marks": 35.0, "attendance_pct": 85.0},
            {"student_id": "S2", "semester": 2, "subject": "Statistics", "marks": 38.0, "attendance_pct": 85.0},
            {"student_id": "S3", "semester": 1, "subject": "Mathematics", "marks": 70.0, "attendance_pct": 65.0},
            {"student_id": "S3", "semester": 1, "subject": "Statistics", "marks": 75.0, "attendance_pct": 65.0},
        ]
    )


# TC-01: Successful CSV loading
def test_01_successful_csv_loading() -> None:
    df, err = load_csv(DEFAULT_DATASET_PATH)
    assert err is None
    assert df is not None
    assert len(df) == 1800
    assert df["student_id"].nunique() == 120
    assert df["semester"].nunique() == 3
    assert df["subject"].nunique() == 5


# TC-02: Missing values
def test_02_missing_values_rejected_safely() -> None:
    raw = pd.DataFrame(
        [
            {"student_id": "S1", "semester": 1, "subject": "Math", "marks": 75, "attendance_pct": 88.0},
            {"student_id": "S2", "semester": 1, "subject": "Math", "marks": None, "attendance_pct": 80.0},
            {"student_id": None, "semester": 1, "subject": "Math", "marks": 60, "attendance_pct": 70.0},
        ]
    )
    cleaned, report = clean_student_data(raw)
    assert len(cleaned) == 1
    assert report.valid_records == 1
    assert report.rejected_records == 2
    assert report.missing_values_rows == 2


# TC-03: Duplicate records
def test_03_duplicate_records_removed() -> None:
    raw = pd.DataFrame(
        [
            {"student_id": "S1", "semester": 1, "subject": "Math", "marks": 80, "attendance_pct": 90},
            {"student_id": "S1", "semester": 1, "subject": "Math", "marks": 80, "attendance_pct": 90},
            {"student_id": "S1", "semester": 1, "subject": "Stats", "marks": 70, "attendance_pct": 90},
        ]
    )
    cleaned, report = clean_student_data(raw)
    assert len(cleaned) == 2
    assert report.duplicate_records_removed == 1
    assert report.rejected_records == 1


# TC-04: Invalid marks (<0 or >100 or non-numeric)
def test_04_invalid_marks_rejected() -> None:
    raw = pd.DataFrame(
        [
            {"student_id": "S1", "semester": 1, "subject": "Math", "marks": -5, "attendance_pct": 85},
            {"student_id": "S2", "semester": 1, "subject": "Math", "marks": 105, "attendance_pct": 85},
            {"student_id": "S3", "semester": 1, "subject": "Math", "marks": "abc", "attendance_pct": 85},
            {"student_id": "S4", "semester": 1, "subject": "Math", "marks": 88, "attendance_pct": 85},
        ]
    )
    cleaned, report = clean_student_data(raw)
    assert len(cleaned) == 1
    assert report.invalid_marks_rows == 3
    assert report.rejected_records == 3


# TC-05: Invalid attendance (<0 or >100)
def test_05_invalid_attendance_rejected() -> None:
    raw = pd.DataFrame(
        [
            {"student_id": "S1", "semester": 1, "subject": "Math", "marks": 70, "attendance_pct": -10},
            {"student_id": "S2", "semester": 1, "subject": "Math", "marks": 70, "attendance_pct": 120},
            {"student_id": "S3", "semester": 1, "subject": "Math", "marks": 70, "attendance_pct": 92.5},
        ]
    )
    cleaned, report = clean_student_data(raw)
    assert len(cleaned) == 1
    assert report.invalid_attendance_rows == 2
    assert report.rejected_records == 2


# TC-06: Empty dataset
def test_06_empty_dataset_handled() -> None:
    empty_csv = io.StringIO("")
    df, err = load_csv(empty_csv)
    assert df is None
    assert err is not None and "empty" in err.lower()

    headers_only_csv = io.StringIO("student_id,semester,subject,marks,attendance_pct\n")
    df2, err2 = load_csv(headers_only_csv)
    assert df2 is None
    assert err2 is not None and "zero data rows" in err2.lower()


# TC-07: Incorrect column names
def test_07_incorrect_column_names_handled() -> None:
    bad_csv = io.StringIO("id,sem,course,score,att\nS1,1,Math,80,90\n")
    df, err = load_csv(bad_csv)
    assert df is None
    assert err is not None
    assert "Incorrect column names" in err


# TC-08: Mean calculation
def test_08_mean_calculation() -> None:
    assert calculate_mean([10, 20, 30, 40]) == pytest.approx(25.0)
    assert calculate_mean([]) == 0.0


# TC-09: Variance calculation (population ddof=0)
def test_09_population_variance_calculation() -> None:
    # For [10, 20, 30]: mean=20, squared devs=[100, 0, 100], sum/3 = 66.6667
    var_val = calculate_population_variance([10, 20, 30])
    assert var_val == pytest.approx(200.0 / 3.0, rel=1e-6)
    assert var_val == pytest.approx(float(np.var([10, 20, 30], ddof=0)), rel=1e-6)


# TC-10: Correlation calculation
def test_10_pearson_correlation_calculation() -> None:
    pos = calculate_pearson_correlation([50, 60, 70, 80, 90], [45, 55, 65, 75, 85])
    assert pos.coefficient == pytest.approx(1.0, abs=1e-6)
    assert pos.interpretation == "Strong positive relationship"

    neg = calculate_pearson_correlation([50, 60, 70, 80, 90], [90, 80, 70, 60, 50])
    assert neg.coefficient == pytest.approx(-1.0, abs=1e-6)
    assert neg.interpretation == "Strong negative relationship"
    assert "does not establish causation" in pos.disclaimer.lower()


# TC-11: Linear trend calculation
def test_11_linear_trend_calculation() -> None:
    # Exact line y = 5x + 55
    trend = calculate_linear_trend([1, 2, 3], [60.0, 65.0, 70.0])
    assert trend.slope == pytest.approx(5.0, abs=1e-6)
    assert trend.intercept == pytest.approx(55.0, abs=1e-6)
    assert trend.r_squared == pytest.approx(1.0, abs=1e-6)
    assert trend.trend_direction == "Improving"
    assert trend.predicted_means == pytest.approx([60.0, 65.0, 70.0], abs=1e-6)


# TC-12: Risk identification
def test_12_risk_identification_thresholds() -> None:
    cat1, _, _ = classify_student_semester_risk(35.0, 65.0)
    assert cat1 == RISK_HIGH_PRIORITY

    cat2, _, _ = classify_student_semester_risk(39.9, 85.0)
    assert cat2 == RISK_CRITICAL_ACADEMIC

    cat3, _, _ = classify_student_semester_risk(65.0, 74.9)
    assert cat3 == RISK_ATTENDANCE

    cat4, _, _ = classify_student_semester_risk(40.0, 75.0)
    assert cat4 == RISK_NONE

    df = _sample_clean_df()
    risk_df = identify_at_risk_students(df)
    # S1 Sem1 (32.5, 60%) -> High-Priority; S1 Sem2 (55, 80%) -> None
    # S2 Sem1 (85, 90%) -> None; S2 Sem2 (36.5, 85%) -> Critical Academic
    # S3 Sem1 (72.5, 65%) -> Attendance Risk
    cats = dict(zip(zip(risk_df["student_id"], risk_df["semester"]), risk_df["risk_category"]))
    assert cats[("S1", 1)] == RISK_HIGH_PRIORITY
    assert cats[("S1", 2)] == RISK_NONE
    assert cats[("S2", 1)] == RISK_NONE
    assert cats[("S2", 2)] == RISK_CRITICAL_ACADEMIC
    assert cats[("S3", 1)] == RISK_ATTENDANCE


# TC-13: Missing Gemini API key
def test_13_missing_gemini_api_key_uses_fallback() -> None:
    df = _sample_clean_df()
    stats = compute_full_statistics(df)
    risk_df = identify_at_risk_students(df)
    risk_summary = summarize_risk_metrics(risk_df)

    result = generate_overall_ai_insights(stats, risk_summary, api_key="")
    assert result.is_ai_generated is False
    assert "Fallback" in result.source_label
    assert result.error_message is not None
    assert set(result.data.keys()) == set(REQUIRED_AI_JSON_KEYS)


# TC-14: Invalid API response
def test_14_invalid_api_response_handled_and_falls_back() -> None:
    with pytest.raises(ValueError):
        parse_and_validate_ai_json("not valid json at all")

    with pytest.raises(ValueError):
        parse_and_validate_ai_json(json.dumps({"overall_summary": "Only one key"}))

    df = _sample_clean_df()
    stats = compute_full_statistics(df)
    risk_df = identify_at_risk_students(df)
    risk_summary = summarize_risk_metrics(risk_df)

    with patch(
        "modules.ai_analysis._call_gemini_structured_json",
        side_effect=ValueError("Invalid JSON syntax in AI response"),
    ):
        result = generate_overall_ai_insights(stats, risk_summary, api_key="fake-test-key")
        assert result.is_ai_generated is False
        assert "Fallback" in result.source_label
        assert "failed" in (result.error_message or "").lower()
        assert set(result.data.keys()) == set(REQUIRED_AI_JSON_KEYS)


# TC-15: Report generation (CSV, JSON, Overall PDF, Student PDF)
def test_15_report_generation_csv_json_pdf() -> None:
    df = _sample_clean_df()
    cleaned_df, cleaning_report = clean_student_data(df)
    stats = compute_full_statistics(cleaned_df)
    risk_df = identify_at_risk_students(cleaned_df)
    risk_summary = summarize_risk_metrics(risk_df)
    ai_res = generate_overall_ai_insights(stats, risk_summary, api_key="")

    csv_bytes = export_dataframe_to_csv_bytes(cleaned_df)
    assert b"student_id,semester,subject,marks,attendance_pct" in csv_bytes

    ar_bytes = export_at_risk_csv_bytes(risk_df)
    assert b"High-Priority Risk" in ar_bytes

    json_bytes = export_json_summary_bytes(ai_res)
    parsed_json = json.loads(json_bytes.decode("utf-8"))
    assert "summary" in parsed_json
    assert set(parsed_json["summary"].keys()) == set(REQUIRED_AI_JSON_KEYS)

    overall_pdf = generate_overall_pdf_report(
        cleaned_df, cleaning_report, stats, risk_df, risk_summary, ai_res
    )
    assert overall_pdf.startswith(b"%PDF")
    assert len(overall_pdf) > 5000

    from modules.mathematical_analysis import compute_student_profile

    s1_profile = compute_student_profile(cleaned_df, "S1")
    assert s1_profile is not None
    s1_risk = risk_df[risk_df["student_id"] == "S1"]
    stu_pdf = generate_student_pdf_report(s1_profile, s1_risk, ai_res)
    assert stu_pdf.startswith(b"%PDF")
    assert len(stu_pdf) > 3000
