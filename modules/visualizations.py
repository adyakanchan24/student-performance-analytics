"""Visualization module using Plotly (interactive) and Matplotlib (PDF/statistical)."""

from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Dict

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = os.path.join(tempfile.gettempdir(), "student_analytics_mplconfig")
    os.makedirs(_mpl_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _mpl_dir

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.risk_analysis import (
    RISK_ATTENDANCE,
    RISK_CRITICAL_ACADEMIC,
    RISK_HIGH_PRIORITY,
    RISK_NONE,
)

NAVY = "#1B365D"
LIGHT_BLUE = "#3B82F6"
SKY_BLUE = "#60A5FA"
GREEN = "#16A34A"
ORANGE = "#EA580C"
AMBER = "#F59E0B"
RED = "#DC2626"
SLATE = "#64748B"
GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#0F172A"

RISK_COLOR_MAP: Dict[str, str] = {
    RISK_HIGH_PRIORITY: RED,
    RISK_CRITICAL_ACADEMIC: "#B91C1C",
    RISK_ATTENDANCE: ORANGE,
    RISK_NONE: GREEN,
}


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 390) -> go.Figure:
    """Apply consistent university analytics styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY, family="Inter, Segoe UI, sans-serif")),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_COLOR, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=56, b=48),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color=TEXT_COLOR),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.8)",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR))
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR))
    return fig


def plot_subject_mean_bar(subject_summary_df: pd.DataFrame) -> go.Figure:
    """Chart 1: Subject-wise average marks bar chart."""
    if subject_summary_df.empty:
        return _apply_clean_layout(go.Figure(), "Subject-Wise Average Marks")

    df_sorted = subject_summary_df.sort_values("mean_marks", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df_sorted["mean_marks"],
            y=df_sorted["subject"],
            orientation="h",
            marker=dict(
                color=df_sorted["mean_marks"],
                colorscale=[[0, LIGHT_BLUE], [1, NAVY]],
                line=dict(color=NAVY, width=0.5),
            ),
            text=[f"{v:.2f}" for v in df_sorted["mean_marks"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Mean Marks: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Average Marks (out of 100)", range=[0, 108])
    fig.update_yaxes(title_text="")
    return _apply_clean_layout(fig, "1. Subject-Wise Average Marks")


def plot_subject_boxplot(df: pd.DataFrame) -> go.Figure:
    """Chart 2: Subject-wise marks distribution box plot."""
    if df.empty:
        return _apply_clean_layout(go.Figure(), "Subject-Wise Marks Distribution")

    fig = px.box(
        df,
        x="subject",
        y="marks",
        color="subject",
        color_discrete_sequence=[NAVY, LIGHT_BLUE, "#0284C7", "#2563EB", "#475569"],
        points="outliers",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Subject")
    fig.update_yaxes(title_text="Marks (0-100)", range=[0, 105])
    return _apply_clean_layout(fig, "2. Subject-Wise Marks Distribution (Box Plot)")


def plot_semester_line(semester_summary_df: pd.DataFrame) -> go.Figure:
    """Chart 3: Semester-wise average marks and attendance line chart."""
    if semester_summary_df.empty:
        return _apply_clean_layout(go.Figure(), "Semester-Wise Performance")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=semester_summary_df["semester"],
            y=semester_summary_df["mean_marks"],
            mode="lines+markers+text",
            name="Mean Marks",
            line=dict(color=NAVY, width=3),
            marker=dict(size=9, color=NAVY),
            text=[f"{v:.2f}" for v in semester_summary_df["mean_marks"]],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=semester_summary_df["semester"],
            y=semester_summary_df["mean_attendance"],
            mode="lines+markers",
            name="Mean Attendance %",
            line=dict(color=LIGHT_BLUE, width=2.5, dash="dot"),
            marker=dict(size=8, color=LIGHT_BLUE),
        )
    )
    fig.update_xaxes(
        title_text="Semester",
        tickmode="array",
        tickvals=semester_summary_df["semester"].tolist(),
        ticktext=[f"Sem {int(s)}" for s in semester_summary_df["semester"]],
    )
    fig.update_yaxes(title_text="Percentage / Marks", range=[0, 105])
    return _apply_clean_layout(fig, "3. Semester-Wise Performance & Attendance")


def plot_regression_trend(trend_result: Any) -> go.Figure:
    """Chart 4: Actual semester averages vs linear regression trend estimate."""
    if not trend_result.semesters:
        return _apply_clean_layout(go.Figure(), "Actual vs. Linear Regression Trend")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend_result.semesters,
            y=trend_result.actual_means,
            mode="lines+markers+text",
            name="Actual Mean Marks",
            line=dict(color=NAVY, width=3),
            marker=dict(size=10, color=NAVY),
            text=[f"{v:.2f}" for v in trend_result.actual_means],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend_result.semesters,
            y=trend_result.predicted_means,
            mode="lines+markers",
            name=f"Regression Estimate (y = {trend_result.slope:+.2f}x + {trend_result.intercept:.2f})",
            line=dict(color=ORANGE, width=2.5, dash="dash"),
            marker=dict(size=7, symbol="diamond", color=ORANGE),
        )
    )
    y_min = max(0, min(trend_result.actual_means + trend_result.predicted_means) - 8)
    y_max = min(105, max(trend_result.actual_means + trend_result.predicted_means) + 8)
    fig.update_xaxes(
        title_text="Semester",
        tickmode="array",
        tickvals=trend_result.semesters,
        ticktext=[f"Sem {s}" for s in trend_result.semesters],
    )
    fig.update_yaxes(title_text="Average Marks", range=[y_min, y_max])
    return _apply_clean_layout(
        fig,
        f"4. Actual Performance vs. Linear Trend ({trend_result.trend_direction})",
    )


def plot_attendance_vs_marks_scatter(df: pd.DataFrame) -> go.Figure:
    """Chart 5: Attendance vs marks scatter plot with OLS linear fit line."""
    if df.empty:
        return _apply_clean_layout(go.Figure(), "Attendance vs. Marks")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["attendance_pct"],
            y=df["marks"],
            mode="markers",
            name="Records",
            marker=dict(
                size=6,
                color=LIGHT_BLUE,
                opacity=0.55,
                line=dict(width=0.5, color=NAVY),
            ),
            text=df["student_id"] + " | " + df["subject"] + " (Sem " + df["semester"].astype(str) + ")",
            hovertemplate="<b>%{text}</b><br>Attendance: %{x:.1f}%<br>Marks: %{y:.1f}<extra></extra>",
        )
    )

    if len(df) >= 2 and df["attendance_pct"].std(ddof=0) > 0:
        x_vals = df["attendance_pct"].to_numpy(dtype=np.float64)
        y_vals = df["marks"].to_numpy(dtype=np.float64)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(float(x_vals.min()), float(x_vals.max()), 50)
        y_line = slope * x_line + intercept
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name=f"Linear Fit (slope={slope:+.2f})",
                line=dict(color=RED, width=2.5),
            )
        )

    fig.update_xaxes(title_text="Attendance Percentage (%)", range=[0, 105])
    fig.update_yaxes(title_text="Marks (out of 100)", range=[0, 105])
    return _apply_clean_layout(fig, "5. Attendance vs. Marks (Scatter with Trend Line)")


def plot_risk_distribution_donut(risk_df: pd.DataFrame) -> go.Figure:
    """Chart 6: Student risk distribution donut chart."""
    if risk_df.empty:
        return _apply_clean_layout(go.Figure(), "Student Risk Distribution")

    counts = risk_df["risk_category"].value_counts().reset_index()
    counts.columns = ["risk_category", "count"]
    colors = [RISK_COLOR_MAP.get(cat, SLATE) for cat in counts["risk_category"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["risk_category"],
                values=counts["count"],
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    return _apply_clean_layout(fig, "6. Student-Semester Risk Distribution (Donut)")


def plot_marks_histogram(df: pd.DataFrame) -> go.Figure:
    """Chart 7: Overall marks distribution histogram."""
    if df.empty:
        return _apply_clean_layout(go.Figure(), "Marks Distribution")

    fig = px.histogram(
        df,
        x="marks",
        nbins=20,
        color_discrete_sequence=[LIGHT_BLUE],
    )
    fig.update_traces(marker_line_color=NAVY, marker_line_width=1)
    mean_val = float(df["marks"].mean())
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=RED,
        annotation_text=f"Mean: {mean_val:.2f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=40,
        line_dash="dot",
        line_color=ORANGE,
        annotation_text="Risk Threshold (40)",
        annotation_position="top left",
    )
    fig.update_xaxes(title_text="Marks (0-100)", range=[0, 102])
    fig.update_yaxes(title_text="Number of Records")
    return _apply_clean_layout(fig, "7. Marks Distribution Histogram")


def plot_subject_variance_bar(subject_summary_df: pd.DataFrame) -> go.Figure:
    """Chart 8: Subject-wise population variance bar chart."""
    if subject_summary_df.empty:
        return _apply_clean_layout(go.Figure(), "Subject-Wise Population Variance")

    df_sorted = subject_summary_df.sort_values("population_variance", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=df_sorted["subject"],
            y=df_sorted["population_variance"],
            marker=dict(color=SKY_BLUE, line=dict(color=NAVY, width=1)),
            text=[f"{v:.2f}" for v in df_sorted["population_variance"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>Population Variance (ddof=0): %{y:.2f}<extra></extra>"
            ),
        )
    )
    y_max = float(df_sorted["population_variance"].max()) * 1.18 if len(df_sorted) else 100
    fig.update_xaxes(title_text="Subject")
    fig.update_yaxes(title_text="Population Variance (ddof=0)", range=[0, y_max])
    return _apply_clean_layout(fig, "8. Subject-Wise Population Variance (ddof=0)")


def plot_student_subject_bar(student_subject_df: pd.DataFrame, student_id: str) -> go.Figure:
    """Individual student subject-wise average marks bar chart."""
    if student_subject_df.empty:
        return _apply_clean_layout(go.Figure(), f"Subject Performance - {student_id}")

    colors = [
        RED if v < 40 else (ORANGE if v < 55 else GREEN if v >= 75 else LIGHT_BLUE)
        for v in student_subject_df["mean_marks"]
    ]
    fig = go.Figure(
        go.Bar(
            x=student_subject_df["subject"],
            y=student_subject_df["mean_marks"],
            marker=dict(color=colors, line=dict(color=NAVY, width=0.8)),
            text=[f"{v:.1f}" for v in student_subject_df["mean_marks"]],
            textposition="outside",
        )
    )
    fig.add_hline(y=40, line_dash="dot", line_color=RED, annotation_text="Pass/Risk Threshold (40)")
    fig.update_xaxes(title_text="Subject")
    fig.update_yaxes(title_text="Average Marks", range=[0, 108])
    return _apply_clean_layout(fig, f"{student_id}: Subject-Wise Average Marks", height=360)


def plot_student_semester_trend(
    student_sem_df: pd.DataFrame,
    trend_result: Any,
    student_id: str,
) -> go.Figure:
    """Individual student semester-wise marks & linear trend chart."""
    if student_sem_df.empty:
        return _apply_clean_layout(go.Figure(), f"Semester Trend - {student_id}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=student_sem_df["semester"],
            y=student_sem_df["mean_marks"],
            mode="lines+markers+text",
            name="Actual Avg Marks",
            line=dict(color=NAVY, width=3),
            marker=dict(size=9, color=NAVY),
            text=[f"{v:.1f}" for v in student_sem_df["mean_marks"]],
            textposition="top center",
        )
    )
    if trend_result.predicted_means:
        fig.add_trace(
            go.Scatter(
                x=trend_result.semesters,
                y=trend_result.predicted_means,
                mode="lines",
                name=f"Trend Estimate (slope {trend_result.slope:+.2f})",
                line=dict(color=ORANGE, width=2, dash="dash"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=student_sem_df["semester"],
            y=student_sem_df["mean_attendance"],
            mode="lines+markers",
            name="Attendance %",
            line=dict(color=GREEN, width=2, dash="dot"),
            marker=dict(size=7, color=GREEN),
        )
    )
    fig.update_xaxes(
        title_text="Semester",
        tickmode="array",
        tickvals=student_sem_df["semester"].tolist(),
        ticktext=[f"Sem {int(s)}" for s in student_sem_df["semester"]],
    )
    fig.update_yaxes(title_text="Score / Attendance %", range=[0, 108])
    return _apply_clean_layout(fig, f"{student_id}: Semester Performance & Trend", height=360)


def create_pdf_overview_charts(
    stats: Dict[str, Any],
    df: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> Dict[str, io.BytesIO]:
    """Generate clean Matplotlib PNG figures in memory for ReportLab PDF embedding."""
    buffers: Dict[str, io.BytesIO] = {}

    # 1. Subject Mean Marks + Regression Trend (2-panel figure)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    subj_df = stats["subject_summary_df"].sort_values("mean_marks", ascending=True)
    axes[0].barh(subj_df["subject"], subj_df["mean_marks"], color=NAVY, alpha=0.9)
    axes[0].set_title("Subject-Wise Mean Marks", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlim(0, 105)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for i, val in enumerate(subj_df["mean_marks"]):
        axes[0].text(val + 1.2, i, f"{val:.1f}", va="center", fontsize=8.5)

    trend = stats["linear_trend"]
    if trend.semesters:
        axes[1].plot(trend.semesters, trend.actual_means, marker="o", color=NAVY, linewidth=2.2, label="Actual Mean")
        axes[1].plot(
            trend.semesters,
            trend.predicted_means,
            marker="D",
            linestyle="--",
            color=ORANGE,
            linewidth=1.8,
            label=f"Trend (m={trend.slope:+.2f})",
        )
        axes[1].set_xticks(trend.semesters)
        axes[1].set_xticklabels([f"Sem {s}" for s in trend.semesters])
        axes[1].set_title("Semester Trend & Linear Regression", fontsize=11, fontweight="bold", color=NAVY)
        axes[1].set_ylabel("Average Marks")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8)

    plt.tight_layout()
    buf1 = io.BytesIO()
    fig.savefig(buf1, format="png", bbox_inches="tight")
    plt.close(fig)
    buf1.seek(0)
    buffers["subject_and_trend"] = buf1

    # 2. Attendance vs Marks Scatter + Risk Distribution (2-panel figure)
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    if not df.empty:
        axes2[0].scatter(df["attendance_pct"], df["marks"], alpha=0.4, s=14, color=LIGHT_BLUE)
        if len(df) >= 2 and df["attendance_pct"].std(ddof=0) > 0:
            x_v = df["attendance_pct"].to_numpy(dtype=np.float64)
            y_v = df["marks"].to_numpy(dtype=np.float64)
            m, c = np.polyfit(x_v, y_v, 1)
            x_l = np.linspace(float(x_v.min()), float(x_v.max()), 50)
            axes2[0].plot(x_l, m * x_l + c, color=RED, linewidth=2)
        axes2[0].set_title("Attendance % vs. Marks", fontsize=11, fontweight="bold", color=NAVY)
        axes2[0].set_xlabel("Attendance %")
        axes2[0].set_ylabel("Marks")
        axes2[0].set_xlim(0, 105)
        axes2[0].set_ylim(0, 105)
        axes2[0].grid(True, linestyle="--", alpha=0.4)

    if not risk_df.empty:
        rc = risk_df["risk_category"].value_counts()
        colors = [RISK_COLOR_MAP.get(k, SLATE) for k in rc.index]
        axes2[1].pie(
            rc.values,
            labels=rc.index,
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
            textprops={"fontsize": 8},
        )
        axes2[1].set_title("Student-Semester Risk Distribution", fontsize=11, fontweight="bold", color=NAVY)

    plt.tight_layout()
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", bbox_inches="tight")
    plt.close(fig2)
    buf2.seek(0)
    buffers["scatter_and_risk"] = buf2

    return buffers


def create_pdf_student_chart(profile: Dict[str, Any]) -> io.BytesIO:
    """Generate a 2-panel Matplotlib PNG chart for an individual student PDF report."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), dpi=160)
    subj_df = profile["subject_summary_df"]
    sem_df = profile["semester_summary_df"]
    trend = profile["trend"]

    colors = [
        RED if v < 40 else (ORANGE if v < 55 else GREEN if v >= 75 else LIGHT_BLUE)
        for v in subj_df["mean_marks"]
    ]
    axes[0].barh(subj_df["subject"], subj_df["mean_marks"], color=colors)
    axes[0].axvline(40, color=RED, linestyle=":", linewidth=1.2)
    axes[0].set_xlim(0, 108)
    axes[0].set_title(f"{profile['student_id']} - Subject Averages", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for i, val in enumerate(subj_df["mean_marks"]):
        axes[0].text(val + 1.2, i, f"{val:.1f}", va="center", fontsize=8)

    axes[1].plot(sem_df["semester"], sem_df["mean_marks"], marker="o", color=NAVY, linewidth=2.2, label="Avg Marks")
    axes[1].plot(sem_df["semester"], sem_df["mean_attendance"], marker="s", linestyle=":", color=GREEN, linewidth=1.8, label="Attendance %")
    if trend.predicted_means:
        axes[1].plot(trend.semesters, trend.predicted_means, linestyle="--", color=ORANGE, linewidth=1.8, label=f"Trend ({trend.slope:+.2f})")
    axes[1].set_xticks(sem_df["semester"].tolist())
    axes[1].set_xticklabels([f"Sem {int(s)}" for s in sem_df["semester"]])
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Semester Marks & Attendance Trend", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf
