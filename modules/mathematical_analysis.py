"""Mathematical and statistical analysis module for Student Performance Analytics.

Implements pure mathematical calculations separately from the Streamlit UI:
- Arithmetic Mean
- Population Variance & Standard Deviation (ddof=0)
- Pearson Correlation Analysis
- Simple Linear Regression Trend Analysis (y = mx + c)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


CAUSATION_DISCLAIMER = (
    "Correlation measures the strength and direction of a linear association "
    "between two variables; it does not establish causation."
)

REGRESSION_ESTIMATE_DISCLAIMER = (
    "Regression trend values are statistical estimates fitted strictly across the "
    "available semesters and should not be treated as guaranteed future predictions."
)


@dataclass
class CorrelationResult:
    """Result of a Pearson correlation calculation."""

    label: str
    coefficient: float
    p_value: float
    sample_size: int
    interpretation: str
    disclaimer: str = CAUSATION_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "coefficient": round(self.coefficient, 4) if np.isfinite(self.coefficient) else None,
            "p_value": round(self.p_value, 6) if np.isfinite(self.p_value) else None,
            "sample_size": self.sample_size,
            "interpretation": self.interpretation,
            "disclaimer": self.disclaimer,
        }


@dataclass
class LinearTrendResult:
    """Result of simple linear regression y = mx + c across semesters."""

    semesters: List[int]
    actual_means: List[float]
    predicted_means: List[float]
    slope: float
    intercept: float
    r_squared: float
    trend_direction: str
    explanation: str
    disclaimer: str = REGRESSION_ESTIMATE_DISCLAIMER

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "semester": self.semesters,
                "actual_avg_marks": self.actual_means,
                "estimated_trend_marks": self.predicted_means,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "semesters": self.semesters,
            "actual_means": [round(v, 2) for v in self.actual_means],
            "predicted_means": [round(v, 2) for v in self.predicted_means],
            "slope": round(self.slope, 4) if np.isfinite(self.slope) else 0.0,
            "intercept": round(self.intercept, 4) if np.isfinite(self.intercept) else 0.0,
            "r_squared": round(self.r_squared, 4) if np.isfinite(self.r_squared) else 0.0,
            "trend_direction": self.trend_direction,
            "explanation": self.explanation,
            "disclaimer": self.disclaimer,
        }


def calculate_mean(values: Iterable[float]) -> float:
    """Calculate arithmetic mean: Sum of observations / Number of observations."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sum(arr) / arr.size)


def calculate_population_variance(values: Iterable[float]) -> float:
    """Calculate population variance using NumPy with ddof=0."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.var(arr, ddof=0))


def calculate_population_std(values: Iterable[float]) -> float:
    """Calculate population standard deviation using NumPy with ddof=0."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.std(arr, ddof=0))


def interpret_correlation(r: float) -> str:
    """Classify Pearson correlation coefficient according to standard thresholds."""
    if not np.isfinite(r):
        return "Undefined (insufficient variation in data)"
    if r >= 0.70:
        return "Strong positive relationship"
    if r >= 0.30:
        return "Moderate positive relationship"
    if r > -0.30:
        return "Weak linear relationship"
    if r > -0.70:
        return "Moderate negative relationship"
    return "Strong negative relationship"


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute I_x(a, b) for exact Student-t two-tailed p-values."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def calculate_pearson_correlation(
    x: Iterable[float],
    y: Iterable[float],
    label: str = "Correlation",
) -> CorrelationResult:
    """Compute Pearson correlation coefficient r and p-value using NumPy/Pandas (or SciPy)."""
    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)

    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_clean = x_arr[valid_mask]
    y_clean = y_arr[valid_mask]
    n = int(x_clean.size)

    if n < 2 or np.std(x_clean, ddof=0) == 0.0 or np.std(y_clean, ddof=0) == 0.0:
        return CorrelationResult(
            label=label,
            coefficient=0.0,
            p_value=1.0,
            sample_size=n,
            interpretation="Undefined (constant values or fewer than 2 observations)",
        )

    r_float = float(np.clip(np.corrcoef(x_clean, y_clean)[0, 1], -1.0, 1.0))
    if n == 2:
        p_float = 0.0 if abs(r_float) == 1.0 else 1.0
    elif abs(r_float) >= 1.0 - 1e-15:
        p_float = 0.0
    else:
        df = n - 2
        t_sq = df * (r_float * r_float) / (1.0 - r_float * r_float)
        x_beta = df / (df + t_sq)
        p_float = float(_regularized_incomplete_beta(df / 2.0, 0.5, x_beta))

    return CorrelationResult(
        label=label,
        coefficient=r_float,
        p_value=p_float,
        sample_size=n,
        interpretation=interpret_correlation(r_float),
    )


def calculate_linear_trend(
    semesters: Iterable[int],
    avg_marks: Iterable[float],
    stability_threshold: float = 0.5,
) -> LinearTrendResult:
    """Fit simple linear regression y = mx + c using NumPy polyfit."""
    sem_arr = np.asarray(list(semesters), dtype=np.float64)
    marks_arr = np.asarray(list(avg_marks), dtype=np.float64)

    if sem_arr.size == 0 or marks_arr.size == 0:
        return LinearTrendResult(
            semesters=[],
            actual_means=[],
            predicted_means=[],
            slope=0.0,
            intercept=0.0,
            r_squared=0.0,
            trend_direction="Insufficient data",
            explanation="No semester observations are available to fit a linear trend.",
        )

    order = np.argsort(sem_arr)
    sem_sorted = sem_arr[order]
    marks_sorted = marks_arr[order]
    sem_ints = [int(s) for s in sem_sorted]
    actual_list = [float(m) for m in marks_sorted]

    if sem_sorted.size < 2 or np.unique(sem_sorted).size < 2:
        mean_val = float(np.mean(marks_sorted))
        return LinearTrendResult(
            semesters=sem_ints,
            actual_means=actual_list,
            predicted_means=[mean_val for _ in actual_list],
            slope=0.0,
            intercept=mean_val,
            r_squared=0.0,
            trend_direction="Insufficient semesters",
            explanation=(
                "At least two distinct semesters are required to estimate a linear "
                "performance slope."
            ),
        )

    slope, intercept = np.polyfit(sem_sorted, marks_sorted, 1)
    slope = float(slope)
    intercept = float(intercept)
    predicted = slope * sem_sorted + intercept

    ss_res = float(np.sum((marks_sorted - predicted) ** 2))
    ss_tot = float(np.sum((marks_sorted - np.mean(marks_sorted)) ** 2))
    r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

    if slope >= stability_threshold:
        direction = "Improving"
        explanation = (
            f"Average marks show an improving trend across the observed semesters, "
            f"rising by an estimated {slope:+.2f} marks per semester "
            f"(R² = {r_squared:.4f})."
        )
    elif slope <= -stability_threshold:
        direction = "Declining"
        explanation = (
            f"Average marks show a declining trend across the observed semesters, "
            f"changing by an estimated {slope:+.2f} marks per semester "
            f"(R² = {r_squared:.4f})."
        )
    else:
        direction = "Remaining Stable"
        explanation = (
            f"Average marks remain relatively stable across the observed semesters, "
            f"with a modest estimated slope of {slope:+.2f} marks per semester "
            f"(R² = {r_squared:.4f})."
        )

    return LinearTrendResult(
        semesters=sem_ints,
        actual_means=actual_list,
        predicted_means=[float(p) for p in predicted],
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        trend_direction=direction,
        explanation=explanation,
    )


def interpret_consistency(
    overall_std: float,
    subject_summary_df: pd.DataFrame,
) -> str:
    """Explain what population variance and std dev indicate about consistency."""
    if subject_summary_df.empty:
        return "No subject data available to evaluate performance consistency."

    if overall_std < 10:
        spread_level = "high consistency (narrow spread around the mean)"
    elif overall_std <= 16:
        spread_level = "moderate variability across student scores"
    else:
        spread_level = "wide dispersion (substantial gap between high and low performers)"

    most_consistent = subject_summary_df.sort_values(
        "population_variance", ascending=True
    ).iloc[0]
    least_consistent = subject_summary_df.sort_values(
        "population_variance", ascending=False
    ).iloc[0]

    return (
        f"Overall population standard deviation is {overall_std:.2f} marks, indicating "
        f"{spread_level}. Across subjects, {most_consistent['subject']} exhibits the "
        f"highest consistency (lowest variance = {most_consistent['population_variance']:.2f}, "
        f"SD = {most_consistent['std_dev']:.2f}), whereas {least_consistent['subject']} "
        f"shows the widest spread (variance = {least_consistent['population_variance']:.2f}, "
        f"SD = {least_consistent['std_dev']:.2f})."
    )


def compute_full_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute all required mathematical and statistical metrics from a cleaned DataFrame."""
    if df is None or df.empty:
        empty_corr = CorrelationResult("N/A", 0.0, 1.0, 0, "No data available")
        empty_trend = calculate_linear_trend([], [])
        return {
            "total_records": 0,
            "unique_students": 0,
            "unique_semesters": 0,
            "unique_subjects": 0,
            "overall_mean_marks": 0.0,
            "overall_mean_attendance": 0.0,
            "overall_variance_marks": 0.0,
            "overall_std_marks": 0.0,
            "subject_summary_df": pd.DataFrame(),
            "semester_summary_df": pd.DataFrame(),
            "student_overall_summary_df": pd.DataFrame(),
            "student_semester_summary_df": pd.DataFrame(),
            "consistency_explanation": "No records available.",
            "corr_record_level": empty_corr,
            "corr_student_overall": empty_corr,
            "corr_student_semester": empty_corr,
            "linear_trend": empty_trend,
        }

    overall_mean_marks = calculate_mean(df["marks"])
    overall_mean_attendance = calculate_mean(df["attendance_pct"])
    overall_variance_marks = calculate_population_variance(df["marks"])
    overall_std_marks = calculate_population_std(df["marks"])

    # Subject-wise statistics using population variance (ddof=0)
    subject_rows: List[Dict[str, Any]] = []
    for subj, grp in df.groupby("subject", sort=True):
        marks_vals = grp["marks"].to_numpy(dtype=np.float64)
        att_vals = grp["attendance_pct"].to_numpy(dtype=np.float64)
        subject_rows.append(
            {
                "subject": subj,
                "record_count": int(len(grp)),
                "mean_marks": calculate_mean(marks_vals),
                "population_variance": calculate_population_variance(marks_vals),
                "std_dev": calculate_population_std(marks_vals),
                "min_marks": float(np.min(marks_vals)),
                "median_marks": float(np.median(marks_vals)),
                "max_marks": float(np.max(marks_vals)),
                "mean_attendance": calculate_mean(att_vals),
            }
        )
    subject_summary_df = pd.DataFrame(subject_rows).sort_values(
        "mean_marks", ascending=False
    ).reset_index(drop=True)

    # Semester-wise statistics
    semester_rows: List[Dict[str, Any]] = []
    for sem, grp in df.groupby("semester", sort=True):
        marks_vals = grp["marks"].to_numpy(dtype=np.float64)
        att_vals = grp["attendance_pct"].to_numpy(dtype=np.float64)
        semester_rows.append(
            {
                "semester": int(sem),
                "record_count": int(len(grp)),
                "student_count": int(grp["student_id"].nunique()),
                "mean_marks": calculate_mean(marks_vals),
                "population_variance": calculate_population_variance(marks_vals),
                "std_dev": calculate_population_std(marks_vals),
                "mean_attendance": calculate_mean(att_vals),
            }
        )
    semester_summary_df = pd.DataFrame(semester_rows).sort_values("semester").reset_index(
        drop=True
    )

    # Individual student overall average marks
    student_overall_rows: List[Dict[str, Any]] = []
    for sid, grp in df.groupby("student_id", sort=True):
        marks_vals = grp["marks"].to_numpy(dtype=np.float64)
        att_vals = grp["attendance_pct"].to_numpy(dtype=np.float64)
        student_overall_rows.append(
            {
                "student_id": sid,
                "records_count": int(len(grp)),
                "semesters_count": int(grp["semester"].nunique()),
                "mean_marks": calculate_mean(marks_vals),
                "population_variance": calculate_population_variance(marks_vals),
                "std_dev": calculate_population_std(marks_vals),
                "mean_attendance": calculate_mean(att_vals),
            }
        )
    student_overall_summary_df = pd.DataFrame(student_overall_rows).sort_values(
        "student_id"
    ).reset_index(drop=True)

    # Student-semester average marks & attendance
    student_sem_rows: List[Dict[str, Any]] = []
    for (sid, sem), grp in df.groupby(["student_id", "semester"], sort=True):
        student_sem_rows.append(
            {
                "student_id": sid,
                "semester": int(sem),
                "subject_count": int(len(grp)),
                "mean_marks": calculate_mean(grp["marks"]),
                "mean_attendance": calculate_mean(grp["attendance_pct"]),
            }
        )
    student_semester_summary_df = pd.DataFrame(student_sem_rows).sort_values(
        ["student_id", "semester"]
    ).reset_index(drop=True)

    # Correlations
    corr_record_level = calculate_pearson_correlation(
        df["attendance_pct"],
        df["marks"],
        label="Attendance % vs. Subject Marks (All Records)",
    )
    corr_student_overall = calculate_pearson_correlation(
        student_overall_summary_df["mean_attendance"],
        student_overall_summary_df["mean_marks"],
        label="Student Mean Attendance % vs. Student Overall Average Marks",
    )
    corr_student_semester = calculate_pearson_correlation(
        student_semester_summary_df["mean_attendance"],
        student_semester_summary_df["mean_marks"],
        label="Student-Semester Attendance % vs. Student-Semester Average Marks",
    )

    # Linear trend across semesters
    linear_trend = calculate_linear_trend(
        semester_summary_df["semester"],
        semester_summary_df["mean_marks"],
    )

    consistency_explanation = interpret_consistency(overall_std_marks, subject_summary_df)

    return {
        "total_records": int(len(df)),
        "unique_students": int(df["student_id"].nunique()),
        "unique_semesters": int(df["semester"].nunique()),
        "unique_subjects": int(df["subject"].nunique()),
        "overall_mean_marks": overall_mean_marks,
        "overall_mean_attendance": overall_mean_attendance,
        "overall_variance_marks": overall_variance_marks,
        "overall_std_marks": overall_std_marks,
        "subject_summary_df": subject_summary_df,
        "semester_summary_df": semester_summary_df,
        "student_overall_summary_df": student_overall_summary_df,
        "student_semester_summary_df": student_semester_summary_df,
        "consistency_explanation": consistency_explanation,
        "corr_record_level": corr_record_level,
        "corr_student_overall": corr_student_overall,
        "corr_student_semester": corr_student_semester,
        "linear_trend": linear_trend,
    }


def compute_student_profile(df: pd.DataFrame, student_id: str) -> Optional[Dict[str, Any]]:
    """Compute strictly isolated analytics for a single student_id."""
    if df is None or df.empty:
        return None

    student_df = df[df["student_id"] == student_id].copy()
    if student_df.empty:
        return None

    overall_mean = calculate_mean(student_df["marks"])
    overall_attendance = calculate_mean(student_df["attendance_pct"])
    overall_variance = calculate_population_variance(student_df["marks"])
    overall_std = calculate_population_std(student_df["marks"])

    subject_df = (
        student_df.groupby("subject", as_index=False)
        .agg(
            mean_marks=("marks", calculate_mean),
            min_marks=("marks", "min"),
            max_marks=("marks", "max"),
            records=("marks", "count"),
        )
        .sort_values("mean_marks", ascending=False)
        .reset_index(drop=True)
    )

    semester_df = (
        student_df.groupby("semester", as_index=False)
        .agg(
            mean_marks=("marks", calculate_mean),
            mean_attendance=("attendance_pct", calculate_mean),
            subjects_taken=("subject", "count"),
        )
        .sort_values("semester")
        .reset_index(drop=True)
    )

    trend = calculate_linear_trend(semester_df["semester"], semester_df["mean_marks"])

    strongest_row = subject_df.iloc[0]
    weakest_row = subject_df.iloc[-1]

    return {
        "student_id": student_id,
        "raw_records": student_df.sort_values(["semester", "subject"]).reset_index(drop=True),
        "overall_mean_marks": overall_mean,
        "overall_mean_attendance": overall_attendance,
        "overall_variance_marks": overall_variance,
        "overall_std_marks": overall_std,
        "subject_summary_df": subject_df,
        "semester_summary_df": semester_df,
        "trend": trend,
        "strongest_subject": str(strongest_row["subject"]),
        "strongest_subject_marks": float(strongest_row["mean_marks"]),
        "weakest_subject": str(weakest_row["subject"]),
        "weakest_subject_marks": float(weakest_row["mean_marks"]),
    }
