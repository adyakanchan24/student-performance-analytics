"""Report generation module (CSV, JSON, and ReportLab PDF exports)."""

from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.ai_analysis import AIAnalysisResult
from modules.data_cleaning import CleaningReport
from modules.risk_analysis import RISK_DISCLAIMER, RISK_NONE
from modules.visualizations import (
    create_pdf_overview_charts,
    create_pdf_student_chart,
)

NAVY_HEX = "#1B365D"
LIGHT_BLUE_HEX = "#EFF6FF"
BORDER_HEX = "#CBD5E1"


def export_dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export a DataFrame as UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_at_risk_csv_bytes(risk_df: pd.DataFrame) -> bytes:
    """Export only at-risk student-semester records as UTF-8 CSV bytes."""
    if risk_df is None or risk_df.empty:
        return pd.DataFrame(
            columns=[
                "student_id",
                "semester",
                "average_marks",
                "attendance_pct",
                "risk_category",
                "reason",
                "recommended_action",
            ]
        ).to_csv(index=False).encode("utf-8")
    at_risk_only = risk_df[risk_df["risk_category"] != RISK_NONE].copy()
    return at_risk_only.to_csv(index=False).encode("utf-8")


def export_json_summary_bytes(ai_result: AIAnalysisResult) -> bytes:
    """Export structured AI/fallback summary JSON with metadata."""
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": ai_result.source_label,
        "is_ai_generated": ai_result.is_ai_generated,
        "summary": ai_result.data,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def _build_pdf_styles() -> Dict[str, ParagraphStyle]:
    """Create consistent typography styles for ReportLab PDF documents."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            textColor=colors.HexColor(NAVY_HEX),
            spaceAfter=6,
            alignment=0,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        ),
        "h2": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            textColor=colors.HexColor(NAVY_HEX),
            spaceBefore=12,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyTextClean",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=5,
        ),
        "formula": ParagraphStyle(
            "FormulaBlock",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=8.8,
            leading=12.5,
            backColor=colors.HexColor("#F1F5F9"),
            textColor=colors.HexColor("#1E293B"),
            leftIndent=8,
            rightIndent=8,
            spaceBefore=3,
            spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "CaptionNote",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#475569"),
            spaceAfter=6,
        ),
    }


def _styled_table(
    data: list[list[Any]],
    col_widths: Optional[list[float]] = None,
) -> Table:
    """Create a cleanly styled ReportLab table."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY_HEX)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.8),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_BLUE_HEX)]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER_HEX)),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def generate_overall_pdf_report(
    df: pd.DataFrame,
    cleaning_report: CleaningReport,
    stats: Dict[str, Any],
    risk_df: pd.DataFrame,
    risk_summary: Dict[str, Any],
    ai_result: AIAnalysisResult,
) -> bytes:
    """Build a complete overall analytical PDF report and return bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = _build_pdf_styles()
    elements: list[Any] = []
    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Header
    elements.append(Paragraph("AI-Powered Student Performance Analytics", styles["title"]))
    elements.append(
        Paragraph(
            f"Problem Statement PS2 | Comprehensive Analytical Report | Generated on: {generated_ts}",
            styles["subtitle"],
        )
    )

    # 1. Dataset Overview
    elements.append(Paragraph("1. Dataset Overview & Data Quality Summary", styles["h2"]))
    overview_data = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Unique Students",
            str(stats["unique_students"]),
            "Raw Records Loaded",
            str(cleaning_report.total_raw_records),
        ],
        [
            "Semesters Covered",
            str(stats["unique_semesters"]),
            "Valid Records Retained",
            str(cleaning_report.valid_records),
        ],
        [
            "Subjects Analyzed",
            str(stats["unique_subjects"]),
            "Rejected Invalid/Duplicate Rows",
            str(cleaning_report.rejected_records),
        ],
    ]
    elements.append(_styled_table(overview_data, col_widths=[1.75 * inch, 1.55 * inch, 2.0 * inch, 1.4 * inch]))
    elements.append(Spacer(1, 8))

    # 2. Mathematical Formulas
    elements.append(Paragraph("2. Mathematical & Statistical Formulas", styles["h2"]))
    elements.append(
        Paragraph(
            "• Mean: Mean = (Sum of observations) / N<br/>"
            "• Population Variance (ddof = 0): sigma^2 = Sum((x_i - mean)^2) / N ;  "
            "Standard Deviation: sigma = sqrt(sigma^2)<br/>"
            "• Pearson Correlation: r = Cov(X, Y) / (sigma_X * sigma_Y)<br/>"
            "• Linear Regression Trend: y = m*x + c (x = Semester number, y = Average marks)",
            styles["formula"],
        )
    )

    # 3. Calculated Results
    elements.append(Paragraph("3. Overall Calculated Results", styles["h2"]))
    corr_rec = stats["corr_record_level"]
    corr_stu = stats["corr_student_overall"]
    trend = stats["linear_trend"]
    kpi_table_data = [
        ["Statistical Measure", "Calculated Value", "Interpretation / Notes"],
        ["Overall Mean Marks", f"{stats['overall_mean_marks']:.2f} / 100", "Arithmetic mean across all valid records"],
        ["Overall Mean Attendance", f"{stats['overall_mean_attendance']:.2f}%", "Average attendance percentage"],
        [
            "Population Variance & SD",
            f"Var = {stats['overall_variance_marks']:.2f} | SD = {stats['overall_std_marks']:.2f}",
            "Calculated with NumPy ddof=0",
        ],
        [
            "Correlation (Attendance vs Marks)",
            f"r = {corr_rec.coefficient:+.4f} (p = {corr_rec.p_value:.4g})",
            corr_rec.interpretation,
        ],
        [
            "Correlation (Attendance vs Student Avg)",
            f"r = {corr_stu.coefficient:+.4f} (p = {corr_stu.p_value:.4g})",
            corr_stu.interpretation,
        ],
        [
            "Linear Regression Trend",
            f"y = {trend.slope:+.2f}x + {trend.intercept:.2f} (R^2 = {trend.r_squared:.4f})",
            f"{trend.trend_direction} (descriptive estimate across observed semesters)",
        ],
    ]
    elements.append(_styled_table(kpi_table_data, col_widths=[2.1 * inch, 2.0 * inch, 2.6 * inch]))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(stats["consistency_explanation"], styles["body"]))
    elements.append(Paragraph(f"Note: {corr_rec.disclaimer}", styles["caption"]))

    # Subject Summary Table
    elements.append(Paragraph("4. Subject-Wise Statistical Breakdown", styles["h2"]))
    subj_rows = [["Subject", "Records", "Mean Marks", "Pop. Variance", "Std Dev", "Mean Att %"]]
    for _, row in stats["subject_summary_df"].iterrows():
        subj_rows.append(
            [
                str(row["subject"]),
                str(int(row["record_count"])),
                f"{row['mean_marks']:.2f}",
                f"{row['population_variance']:.2f}",
                f"{row['std_dev']:.2f}",
                f"{row['mean_attendance']:.2f}%",
            ]
        )
    elements.append(_styled_table(subj_rows, col_widths=[1.9 * inch, 0.75 * inch, 1.0 * inch, 1.1 * inch, 0.95 * inch, 1.0 * inch]))
    elements.append(Spacer(1, 8))

    # Semester Summary Table
    elements.append(Paragraph("5. Semester-Wise Performance Trend", styles["h2"]))
    sem_rows = [["Semester", "Students", "Mean Marks", "Estimated Trend Marks", "Pop. Variance", "Mean Att %"]]
    pred_map = dict(zip(trend.semesters, trend.predicted_means))
    for _, row in stats["semester_summary_df"].iterrows():
        sem_num = int(row["semester"])
        sem_rows.append(
            [
                f"Semester {sem_num}",
                str(int(row["student_count"])),
                f"{row['mean_marks']:.2f}",
                f"{pred_map.get(sem_num, row['mean_marks']):.2f}",
                f"{row['population_variance']:.2f}",
                f"{row['mean_attendance']:.2f}%",
            ]
        )
    elements.append(_styled_table(sem_rows, col_widths=[1.05 * inch, 0.8 * inch, 1.05 * inch, 1.5 * inch, 1.2 * inch, 1.1 * inch]))
    elements.append(Spacer(1, 8))

    # Embedded Matplotlib Charts
    elements.append(Paragraph("6. Statistical Visualizations", styles["h2"]))
    chart_buffers = create_pdf_overview_charts(stats, df, risk_df)
    elements.append(Image(chart_buffers["subject_and_trend"], width=6.7 * inch, height=2.55 * inch))
    elements.append(Spacer(1, 6))
    elements.append(Image(chart_buffers["scatter_and_risk"], width=6.7 * inch, height=2.55 * inch))
    elements.append(Spacer(1, 8))

    # 7. Risk Analysis
    elements.append(Paragraph("7. Academic Risk Identification Summary", styles["h2"]))
    cat_counts = risk_summary["category_counts"]
    risk_tbl_data = [["Risk Category", "Student-Semester Count", "Threshold Rule"]]
    rules_map = {
        "High-Priority Risk": "Average marks < 40 AND Attendance < 75%",
        "Critical Academic Risk": "Average marks < 40 (Attendance >= 75%)",
        "Attendance Risk": "Attendance < 75% (Average marks >= 40)",
        "No Current Risk Flag": "Average marks >= 40 AND Attendance >= 75%",
    }
    for cat, count in cat_counts.items():
        risk_tbl_data.append([cat, str(count), rules_map.get(cat, "")])
    elements.append(_styled_table(risk_tbl_data, col_widths=[2.0 * inch, 1.5 * inch, 3.2 * inch]))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(RISK_DISCLAIMER, styles["caption"]))

    at_risk_only = risk_df[risk_df["risk_category"] != RISK_NONE].head(15)
    if not at_risk_only.empty:
        elements.append(Paragraph("Sample At-Risk Student-Semester Records (up to 15 shown):", styles["body"]))
        ar_rows = [["Student ID", "Sem", "Avg Marks", "Att %", "Risk Category", "Reason"]]
        for _, r in at_risk_only.iterrows():
            ar_rows.append(
                [
                    str(r["student_id"]),
                    str(int(r["semester"])),
                    f"{r['average_marks']:.2f}",
                    f"{r['attendance_pct']:.1f}%",
                    str(r["risk_category"]),
                    Paragraph(str(r["reason"]), styles["caption"]),
                ]
            )
        elements.append(_styled_table(ar_rows, col_widths=[0.85 * inch, 0.45 * inch, 0.8 * inch, 0.65 * inch, 1.35 * inch, 2.6 * inch]))
        elements.append(Spacer(1, 8))

    # 8. AI / Analytical Summary & Recommendations
    elements.append(Paragraph(f"8. Analytical Summary & Recommendations ({ai_result.source_label})", styles["h2"]))
    if ai_result.error_message:
        elements.append(Paragraph(f"Notice: {ai_result.error_message}", styles["caption"]))
    elements.append(Paragraph(f"<b>Overall Summary:</b> {ai_result.data['overall_summary']}", styles["body"]))
    elements.append(Paragraph(f"<b>Trend Interpretation:</b> {ai_result.data['trend_interpretation']}", styles["body"]))

    for heading, key in [
        ("Key Strengths", "strengths"),
        ("Areas Requiring Improvement", "weaknesses"),
        ("Risk Observations", "risk_observations"),
        ("Actionable Recommendations", "recommendations"),
    ]:
        elements.append(Paragraph(f"<b>{heading}:</b>", styles["body"]))
        for item in ai_result.data[key]:
            elements.append(Paragraph(f"• {item}", styles["body"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


def generate_student_pdf_report(
    profile: Dict[str, Any],
    student_risk_df: pd.DataFrame,
    ai_result: AIAnalysisResult,
) -> bytes:
    """Generate a strictly isolated individual student PDF report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = _build_pdf_styles()
    elements: list[Any] = []
    sid = profile["student_id"]
    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    elements.append(Paragraph("AI-Powered Student Performance Analytics", styles["title"]))
    elements.append(
        Paragraph(
            f"Individual Student Report | Student ID: {sid} | Generated on: {generated_ts}",
            styles["subtitle"],
        )
    )

    # 1. Student KPIs
    elements.append(Paragraph("1. Student Performance Overview", styles["h2"]))
    trend = profile["trend"]
    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Student ID", sid, "Overall Mean Marks", f"{profile['overall_mean_marks']:.2f} / 100"],
        ["Mean Attendance", f"{profile['overall_mean_attendance']:.2f}%", "Population Std Dev", f"{profile['overall_std_marks']:.2f}"],
        ["Strongest Subject", f"{profile['strongest_subject']} ({profile['strongest_subject_marks']:.1f})", "Needs Improvement", f"{profile['weakest_subject']} ({profile['weakest_subject_marks']:.1f})"],
        ["Linear Trend", trend.trend_direction, "Slope (marks/sem)", f"{trend.slope:+.2f}"],
    ]
    elements.append(_styled_table(kpi_rows, col_widths=[1.45 * inch, 1.9 * inch, 1.5 * inch, 1.85 * inch]))
    elements.append(Spacer(1, 8))

    # 2. Subject-wise Breakdown
    elements.append(Paragraph("2. Subject-Wise Marks Breakdown", styles["h2"]))
    subj_rows = [["Subject", "Mean Marks", "Min Marks", "Max Marks", "Records"]]
    for _, row in profile["subject_summary_df"].iterrows():
        subj_rows.append(
            [
                str(row["subject"]),
                f"{row['mean_marks']:.2f}",
                f"{row['min_marks']:.1f}",
                f"{row['max_marks']:.1f}",
                str(int(row["records"])),
            ]
        )
    elements.append(_styled_table(subj_rows, col_widths=[2.5 * inch, 1.1 * inch, 1.05 * inch, 1.05 * inch, 1.0 * inch]))
    elements.append(Spacer(1, 8))

    # 3. Semester-wise Performance & Risk Status
    elements.append(Paragraph("3. Semester-Wise Performance & Early-Warning Risk Status", styles["h2"]))
    sem_rows = [["Semester", "Avg Marks", "Attendance %", "Risk Category", "Reason"]]
    for _, r in student_risk_df.sort_values("semester").iterrows():
        sem_rows.append(
            [
                f"Semester {int(r['semester'])}",
                f"{r['average_marks']:.2f}",
                f"{r['attendance_pct']:.1f}%",
                str(r["risk_category"]),
                Paragraph(str(r["reason"]), styles["caption"]),
            ]
        )
    elements.append(_styled_table(sem_rows, col_widths=[0.95 * inch, 0.9 * inch, 0.95 * inch, 1.45 * inch, 2.45 * inch]))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(RISK_DISCLAIMER, styles["caption"]))

    # 4. Visual Chart
    elements.append(Paragraph("4. Student Performance Charts", styles["h2"]))
    student_chart_buf = create_pdf_student_chart(profile)
    elements.append(Image(student_chart_buf, width=6.6 * inch, height=2.4 * inch))
    elements.append(Spacer(1, 8))

    # 5. Analytical Summary & Recommendations
    elements.append(Paragraph(f"5. Analytical Summary & Recommendations ({ai_result.source_label})", styles["h2"]))
    if ai_result.error_message:
        elements.append(Paragraph(f"Notice: {ai_result.error_message}", styles["caption"]))
    elements.append(Paragraph(f"<b>Summary:</b> {ai_result.data['overall_summary']}", styles["body"]))
    elements.append(Paragraph(f"<b>Trend Interpretation:</b> {ai_result.data['trend_interpretation']}", styles["body"]))

    for heading, key in [
        ("Academic Strengths", "strengths"),
        ("Areas for Improvement", "weaknesses"),
        ("Risk Observations", "risk_observations"),
        ("Recommendations", "recommendations"),
    ]:
        elements.append(Paragraph(f"<b>{heading}:</b>", styles["body"]))
        for item in ai_result.data[key]:
            elements.append(Paragraph(f"• {item}", styles["body"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
