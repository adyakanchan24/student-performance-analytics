"""Generative AI (Google Gemini) and Python fallback analytics module."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from modules.risk_analysis import (
    RISK_ATTENDANCE,
    RISK_CRITICAL_ACADEMIC,
    RISK_HIGH_PRIORITY,
    RISK_NONE,
)

REQUIRED_AI_JSON_KEYS = (
    "overall_summary",
    "strengths",
    "weaknesses",
    "risk_observations",
    "recommendations",
    "trend_interpretation",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


@dataclass
class AIAnalysisResult:
    """Container for AI-generated or Python-fallback analytical summaries."""

    data: Dict[str, Any]
    is_ai_generated: bool
    source_label: str
    error_message: Optional[str] = None
    model_used: Optional[str] = None


def get_gemini_api_key(env_path: Optional[Path] = None) -> Optional[str]:
    """Load GEMINI_API_KEY securely from .env or environment variables."""
    target_env = env_path or DEFAULT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=True)
    else:
        load_dotenv(override=False)

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key.lower() in {"your_api_key_here", "none", "null"}:
        return None
    return key


def parse_and_validate_ai_json(raw_text: str) -> Dict[str, Any]:
    """Parse and strictly validate the required 6-key JSON schema."""
    if not raw_text or not isinstance(raw_text, str):
        raise ValueError("Empty or non-string response received from Gemini API.")

    cleaned_text = raw_text.strip()
    # Strip optional markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned_text, flags=re.DOTALL)
    if fence_match:
        cleaned_text = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON syntax in AI response: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("AI response JSON root must be an object.")

    missing = [k for k in REQUIRED_AI_JSON_KEYS if k not in parsed]
    if missing:
        raise ValueError(f"AI response JSON is missing required keys: {', '.join(missing)}.")

    for str_key in ("overall_summary", "trend_interpretation"):
        val = parsed.get(str_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field '{str_key}' must be a non-empty string.")
        parsed[str_key] = val.strip()

    for list_key in ("strengths", "weaknesses", "risk_observations", "recommendations"):
        val = parsed.get(list_key)
        if not isinstance(val, list) or not all(isinstance(item, str) and item.strip() for item in val):
            raise ValueError(f"Field '{list_key}' must be a list of non-empty strings.")
        if len(val) == 0:
            raise ValueError(f"Field '{list_key}' must contain at least one item.")
        parsed[list_key] = [item.strip() for item in val]

    # Return only the canonical schema keys in exact order
    return {k: parsed[k] for k in REQUIRED_AI_JSON_KEYS}


def build_overall_stats_payload(
    stats: Dict[str, Any],
    risk_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Prepare compact, calculated aggregate statistics (never raw row dumps)."""
    subj_df = stats["subject_summary_df"]
    sem_df = stats["semester_summary_df"]
    trend = stats["linear_trend"]
    corr_rec = stats["corr_record_level"]
    corr_stu = stats["corr_student_overall"]

    subjects_list = []
    if not subj_df.empty:
        for _, row in subj_df.iterrows():
            subjects_list.append(
                {
                    "subject": str(row["subject"]),
                    "mean_marks": round(float(row["mean_marks"]), 2),
                    "population_variance": round(float(row["population_variance"]), 2),
                    "std_dev": round(float(row["std_dev"]), 2),
                    "mean_attendance_pct": round(float(row["mean_attendance"]), 2),
                }
            )

    semesters_list = []
    if not sem_df.empty:
        for _, row in sem_df.iterrows():
            semesters_list.append(
                {
                    "semester": int(row["semester"]),
                    "mean_marks": round(float(row["mean_marks"]), 2),
                    "mean_attendance_pct": round(float(row["mean_attendance"]), 2),
                    "population_variance": round(float(row["population_variance"]), 2),
                }
            )

    return {
        "cohort_overview": {
            "unique_students": stats["unique_students"],
            "unique_semesters": stats["unique_semesters"],
            "unique_subjects": stats["unique_subjects"],
            "total_valid_records": stats["total_records"],
            "overall_mean_marks": round(float(stats["overall_mean_marks"]), 2),
            "overall_mean_attendance_pct": round(float(stats["overall_mean_attendance"]), 2),
            "overall_population_variance": round(float(stats["overall_variance_marks"]), 2),
            "overall_population_std_dev": round(float(stats["overall_std_marks"]), 2),
        },
        "subject_statistics": subjects_list,
        "semester_statistics": semesters_list,
        "correlations": {
            "attendance_vs_marks_record_level": corr_rec.to_dict(),
            "attendance_vs_student_avg_marks": corr_stu.to_dict(),
        },
        "linear_regression_trend": trend.to_dict(),
        "risk_summary": {
            "total_student_semester_records": risk_summary["total_student_semester_records"],
            "at_risk_student_semester_records": risk_summary["at_risk_records_count"],
            "unique_students_ever_at_risk": risk_summary["unique_students_ever_at_risk"],
            "unique_students_latest_semester_at_risk": risk_summary["unique_students_latest_at_risk"],
            "category_counts_student_semester": risk_summary["category_counts"],
        },
    }


def build_student_stats_payload(
    profile: Dict[str, Any],
    student_risk_df: Any,
) -> Dict[str, Any]:
    """Prepare isolated calculated statistics for a single student only."""
    subj_records = [
        {
            "subject": str(r["subject"]),
            "mean_marks": round(float(r["mean_marks"]), 2),
            "min_marks": round(float(r["min_marks"]), 2),
            "max_marks": round(float(r["max_marks"]), 2),
        }
        for _, r in profile["subject_summary_df"].iterrows()
    ]
    sem_records = []
    for _, r in profile["semester_summary_df"].iterrows():
        sem_num = int(r["semester"])
        risk_row = student_risk_df[student_risk_df["semester"] == sem_num]
        risk_cat = str(risk_row.iloc[0]["risk_category"]) if not risk_row.empty else RISK_NONE
        sem_records.append(
            {
                "semester": sem_num,
                "mean_marks": round(float(r["mean_marks"]), 2),
                "mean_attendance_pct": round(float(r["mean_attendance"]), 2),
                "risk_category": risk_cat,
            }
        )

    return {
        "student_id": profile["student_id"],
        "overall_mean_marks": round(float(profile["overall_mean_marks"]), 2),
        "overall_mean_attendance_pct": round(float(profile["overall_mean_attendance"]), 2),
        "population_std_dev": round(float(profile["overall_std_marks"]), 2),
        "strongest_subject": {
            "subject": profile["strongest_subject"],
            "mean_marks": round(float(profile["strongest_subject_marks"]), 2),
        },
        "subject_needing_improvement": {
            "subject": profile["weakest_subject"],
            "mean_marks": round(float(profile["weakest_subject_marks"]), 2),
        },
        "subject_breakdown": subj_records,
        "semester_breakdown": sem_records,
        "linear_trend": profile["trend"].to_dict(),
    }


def generate_python_fallback_overall(
    stats: Dict[str, Any],
    risk_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate a deterministic, mathematically grounded summary in Python."""
    subj_df = stats["subject_summary_df"]
    trend = stats["linear_trend"]
    corr_rec = stats["corr_record_level"]
    corr_stu = stats["corr_student_overall"]

    if subj_df.empty:
        return {
            "overall_summary": "No valid records are available for analysis.",
            "strengths": ["N/A"],
            "weaknesses": ["N/A"],
            "risk_observations": ["No records evaluated."],
            "recommendations": ["Upload a valid student performance CSV dataset."],
            "trend_interpretation": "Insufficient data for linear trend evaluation.",
        }

    best_subj = subj_df.iloc[0]
    worst_subj = subj_df.iloc[-1]
    most_consistent = subj_df.sort_values("population_variance", ascending=True).iloc[0]
    least_consistent = subj_df.sort_values("population_variance", ascending=False).iloc[0]

    cat_counts = risk_summary["category_counts"]
    high_cnt = cat_counts.get(RISK_HIGH_PRIORITY, 0)
    crit_cnt = cat_counts.get(RISK_CRITICAL_ACADEMIC, 0)
    att_cnt = cat_counts.get(RISK_ATTENDANCE, 0)
    none_cnt = cat_counts.get(RISK_NONE, 0)

    overall_summary = (
        f"Across {stats['unique_students']} unique students, {stats['unique_semesters']} semesters, "
        f"and {stats['unique_subjects']} subjects ({stats['total_records']} valid records), "
        f"the cohort achieved an overall mean mark of {stats['overall_mean_marks']:.2f}/100 "
        f"(population variance = {stats['overall_variance_marks']:.2f}, SD = {stats['overall_std_marks']:.2f}) "
        f"and an average attendance of {stats['overall_mean_attendance']:.2f}%. "
        f"{best_subj['subject']} is the highest-scoring subject ({best_subj['mean_marks']:.2f}), "
        f"while {worst_subj['subject']} recorded the lowest mean ({worst_subj['mean_marks']:.2f})."
    )

    strengths = [
        (
            f"Top-performing subject: {best_subj['subject']} leads with a mean score of "
            f"{best_subj['mean_marks']:.2f} (SD = {best_subj['std_dev']:.2f})."
        ),
        (
            f"Highest score consistency: {most_consistent['subject']} shows the lowest "
            f"population variance ({most_consistent['population_variance']:.2f})."
        ),
        (
            f"Majority baseline stability: {none_cnt} out of {risk_summary['total_student_semester_records']} "
            f"student-semester records carry no current risk flag."
        ),
    ]

    weaknesses = [
        (
            f"Subject requiring focused academic support: {worst_subj['subject']} has the lowest "
            f"average marks at {worst_subj['mean_marks']:.2f}."
        ),
        (
            f"Widest score dispersion: {least_consistent['subject']} shows the largest population "
            f"variance ({least_consistent['population_variance']:.2f}, SD = {least_consistent['std_dev']:.2f})."
        ),
        (
            f"Attendance-marks association: record-level Pearson r = {corr_rec.coefficient:+.4f} "
            f"({corr_rec.interpretation}); student-average r = {corr_stu.coefficient:+.4f} "
            f"({corr_stu.interpretation}). Remember that correlation does not establish causation."
        ),
    ]

    risk_observations = [
        (
            f"{risk_summary['unique_students_ever_at_risk']} unique students triggered at least one "
            f"academic or attendance warning across the observed semesters "
            f"({risk_summary['unique_students_latest_at_risk']} in Semester {risk_summary['latest_semester']})."
        ),
        (
            f"Student-semester breakdown: {high_cnt} High-Priority Risk (marks < 40 & attendance < 75%), "
            f"{crit_cnt} Critical Academic Risk (marks < 40), and {att_cnt} Attendance Risk (attendance < 75%)."
        ),
        (
            "These risk flags act as quantitative early-warning indicators for proactive advising, "
            "not definitive judgments of student capability."
        ),
    ]

    recommendations = [
        (
            f"Conduct targeted remedial workshops and peer-mentoring sessions in {worst_subj['subject']} "
            f"and monitor high-dispersion cohorts in {least_consistent['subject']}."
        ),
        (
            f"Prioritize immediate faculty advising for the {high_cnt} High-Priority Risk and "
            f"{crit_cnt} Critical Academic Risk student-semester cases."
        ),
        (
            f"Deploy automated early attendance nudges whenever a student's attendance dips below 75% "
            f"({att_cnt + high_cnt} student-semester instances observed)."
        ),
    ]

    trend_interpretation = (
        f"Linear regression across semesters yields y = {trend.slope:+.2f}x + {trend.intercept:.2f} "
        f"(R² = {trend.r_squared:.4f}), classifying the cohort trajectory as '{trend.trend_direction}'. "
        f"{trend.explanation} These fitted values are descriptive estimates over the observed semesters."
    )

    return {
        "overall_summary": overall_summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "risk_observations": risk_observations,
        "recommendations": recommendations,
        "trend_interpretation": trend_interpretation,
    }


def generate_python_fallback_student(
    profile: Dict[str, Any],
    student_risk_df: Any,
) -> Dict[str, Any]:
    """Generate a deterministic analytical summary strictly for one student."""
    sid = profile["student_id"]
    trend = profile["trend"]
    mean_m = profile["overall_mean_marks"]
    mean_a = profile["overall_mean_attendance"]

    risk_rows = student_risk_df[student_risk_df["risk_category"] != RISK_NONE]
    latest_risk_row = student_risk_df.sort_values("semester").iloc[-1] if not student_risk_df.empty else None

    overall_summary = (
        f"Student {sid} achieved an overall mean of {mean_m:.2f}/100 across "
        f"{len(profile['semester_summary_df'])} semester(s) with an average attendance of "
        f"{mean_a:.1f}% (population SD = {profile['overall_std_marks']:.2f}). "
        f"Strongest subject is {profile['strongest_subject']} ({profile['strongest_subject_marks']:.2f}), "
        f"while {profile['weakest_subject']} ({profile['weakest_subject_marks']:.2f}) needs the most attention."
    )

    strengths = [
        (
            f"Strongest subject performance in {profile['strongest_subject']} with an average of "
            f"{profile['strongest_subject_marks']:.2f} marks."
        ),
        (
            f"Attendance profile averages {mean_a:.1f}% "
            f"({'meets the 75% benchmark' if mean_a >= 75 else 'below the 75% benchmark'})."
        ),
    ]

    weaknesses = [
        (
            f"Lowest subject average in {profile['weakest_subject']} at "
            f"{profile['weakest_subject_marks']:.2f} marks."
        ),
    ]
    if mean_a < 75.0:
        weaknesses.append(f"Average attendance ({mean_a:.1f}%) is below the 75% institutional threshold.")

    if risk_rows.empty:
        risk_observations = [
            f"Student {sid} has no current risk flags across any recorded semester."
        ]
    else:
        risk_observations = [
            f"Semester {int(r['semester'])}: {r['risk_category']} — {r['reason']}"
            for _, r in risk_rows.iterrows()
        ]

    recommendations = [
        (
            f"Focus weekly revision and practice sets on {profile['weakest_subject']} "
            f"(current average {profile['weakest_subject_marks']:.2f}) while maintaining strengths in "
            f"{profile['strongest_subject']}."
        )
    ]
    if latest_risk_row is not None:
        recommendations.append(str(latest_risk_row["recommended_action"]))

    trend_interpretation = (
        f"Linear regression for {sid} across observed semesters gives y = {trend.slope:+.2f}x + "
        f"{trend.intercept:.2f} (R² = {trend.r_squared:.4f}), indicating a '{trend.trend_direction}' "
        f"pattern. Values represent statistical estimates over observed semesters only."
    )

    return {
        "overall_summary": overall_summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "risk_observations": risk_observations,
        "recommendations": recommendations,
        "trend_interpretation": trend_interpretation,
    }


def _call_gemini_structured_json(
    prompt_text: str,
    api_key: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Invoke Google Gemini API requesting strict JSON output and validate schema."""
    from google import genai
    from google.genai import types

    chosen_model = (model_name or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_GEMINI_MODEL
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=chosen_model,
        contents=prompt_text,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise ValueError("Gemini API returned an empty text payload.")

    return parse_and_validate_ai_json(raw_text)


def generate_overall_ai_insights(
    stats: Dict[str, Any],
    risk_summary: Dict[str, Any],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> AIAnalysisResult:
    """Generate overall cohort insights via Gemini API with Python fallback."""
    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    fallback_data = generate_python_fallback_overall(stats, risk_summary)

    if not resolved_key:
        return AIAnalysisResult(
            data=fallback_data,
            is_ai_generated=False,
            source_label="Python Analytical Fallback (GEMINI_API_KEY not configured)",
            error_message=(
                "GEMINI_API_KEY is missing or unset in .env. Displaying deterministic "
                "Python-generated analytical summary instead."
            ),
        )

    payload = build_overall_stats_payload(stats, risk_summary)
    prompt = (
        "You are an expert university academic data analyst. Analyze the following "
        "pre-calculated statistical metrics for a synthetic student performance dataset. "
        "Do NOT invent or extrapolate any marks, attendance percentages, or statistics "
        "beyond what is provided below. Explicitly note that correlation does not establish "
        "causation and linear regression values are descriptive estimates over observed semesters.\n\n"
        f"Calculated Statistics JSON:\n{json.dumps(payload, indent=2)}\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "overall_summary": "Summary of academic performance",\n'
        '  "strengths": ["Strong-performing areas"],\n'
        '  "weaknesses": ["Areas requiring improvement"],\n'
        '  "risk_observations": ["Important academic risk observations"],\n'
        '  "recommendations": ["Practical recommendations"],\n'
        '  "trend_interpretation": "Performance trend explanation"\n'
        "}"
    )

    chosen_model = (model_name or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_GEMINI_MODEL
    try:
        validated = _call_gemini_structured_json(prompt, resolved_key, model_name=chosen_model)
        return AIAnalysisResult(
            data=validated,
            is_ai_generated=True,
            source_label=f"Google Gemini AI ({chosen_model})",
            error_message=None,
            model_used=chosen_model,
        )
    except Exception as exc:
        return AIAnalysisResult(
            data=fallback_data,
            is_ai_generated=False,
            source_label="Python Analytical Fallback (Gemini API unavailable/error)",
            error_message=f"Gemini API request failed: {exc}. Showing Python fallback summary.",
        )


def generate_student_ai_insights(
    profile: Dict[str, Any],
    student_risk_df: Any,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> AIAnalysisResult:
    """Generate individual student insights via Gemini API with Python fallback."""
    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    fallback_data = generate_python_fallback_student(profile, student_risk_df)

    if not resolved_key:
        return AIAnalysisResult(
            data=fallback_data,
            is_ai_generated=False,
            source_label="Python Analytical Fallback (GEMINI_API_KEY not configured)",
            error_message=(
                "GEMINI_API_KEY is missing or unset in .env. Displaying deterministic "
                "Python-generated student summary instead."
            ),
        )

    payload = build_student_stats_payload(profile, student_risk_df)
    prompt = (
        "You are an academic advisor. Analyze ONLY this single student's calculated metrics. "
        "Do NOT reference any other students and do NOT invent any numbers.\n\n"
        f"Student Statistics JSON:\n{json.dumps(payload, indent=2)}\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "overall_summary": "Summary of this student\'s academic performance",\n'
        '  "strengths": ["Student\'s academic strengths"],\n'
        '  "weaknesses": ["Subjects or attendance areas requiring improvement"],\n'
        '  "risk_observations": ["Risk status explanation across semesters"],\n'
        '  "recommendations": ["Practical study recommendations"],\n'
        '  "trend_interpretation": "Semester performance trend explanation"\n'
        "}"
    )

    chosen_model = (model_name or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_GEMINI_MODEL
    try:
        validated = _call_gemini_structured_json(prompt, resolved_key, model_name=chosen_model)
        return AIAnalysisResult(
            data=validated,
            is_ai_generated=True,
            source_label=f"Google Gemini AI ({chosen_model})",
            error_message=None,
            model_used=chosen_model,
        )
    except Exception as exc:
        return AIAnalysisResult(
            data=fallback_data,
            is_ai_generated=False,
            source_label="Python Analytical Fallback (Gemini API unavailable/error)",
            error_message=f"Gemini API request failed: {exc}. Showing Python fallback summary.",
        )
