# AI-Powered Student Performance Analytics (PS2)

A complete, modular Python & Streamlit web application for analyzing student academic performance and attendance using exact statistical methods, automated academic risk detection, interactive Plotly & Matplotlib visualizations, Google Gemini AI structured insights (with deterministic Python fallback), and downloadable CSV, JSON, and ReportLab PDF reports.

---

## Folder Structure

```text
student-performance-analytics/
│
├── .streamlit/
│   └── config.toml
├── app.py
├── data/
│   └── PS2_synthetic_student_performance.csv
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── mathematical_analysis.py
│   ├── risk_analysis.py
│   ├── visualizations.py
│   ├── ai_analysis.py
│   ├── data_entry.py
│   └── report_generator.py
├── tests/
│   ├── __init__.py
│   └── test_analysis.py
├── .env
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Key Features (8 Application Pages)

1. **Home / Dashboard**: Dynamic KPI cards (Total Students, Overall Average Marks, Average Attendance, Students At Risk, Population Variance, Attendance–Marks Correlation) and 8 interactive Plotly visualizations updated dynamically by sidebar filters.
2. **Dataset Explorer**: Preprocessing & data-cleaning audit summary (missing values, duplicates, out-of-range marks/attendance, invalid semesters, standardized dtypes, rejected row inspection) and interactive dataset browser.
3. **Student Data Entry** *(new)*: Add student records to the existing dataset (default or uploaded CSV) or build a brand-new dataset from scratch. Offers *Quick Entry*, *Single Record*, and *Bulk CSV Upload* with a downloadable template, row preview, shared validation, and duplicate handling, plus a *Manage* tab (remove rows, clear, download). Every entry passes the same validation as CSV data (marks/attendance 0-100, valid semester, no blanks, no duplicates) and all dashboards, risk flags, AI summaries and reports update immediately.
4. **Mathematical Analysis**: Explicit mathematical formulas and dynamic computations for Arithmetic Mean, Population Variance & Standard Deviation (`ddof=0`), Pearson Correlation (`r` and `p-value`), and Simple Linear Regression (`y = mx + c` across semesters).
5. **Student Performance Analysis**: Strictly isolated single-student profile view with subject-wise averages, semester trend, risk status per semester, strongest/weakest subjects, AI/fallback summary, and individual PDF export.
6. **At-Risk Student Identification**: Automated early-warning classification (`High-Priority Risk`, `Critical Academic Risk`, `Attendance Risk`, `No Current Risk Flag`) with category filtering, semester filtering, student search, and CSV export.
7. **AI Insights and Recommendations**: Google Gemini API integration returning validated 6-key structured JSON (`overall_summary`, `strengths`, `weaknesses`, `risk_observations`, `recommendations`, `trend_interpretation`) from calculated statistics, with automatic Python fallback when no API key is present or an API call fails.
8. **Download Reports**: Working downloads for Cleaned Dataset (CSV), At-Risk Student List (CSV), Structured Summary (JSON), Overall Analytical Report (PDF with Matplotlib charts), and Individual Student Report (PDF).

---

## Mathematical Methods Implemented

- **Arithmetic Mean**: $\mu = \frac{\sum x_i}{N}$
- **Population Variance (`ddof=0`)**: $\sigma^2 = \frac{\sum (x_i - \mu)^2}{N}$, $\sigma = \sqrt{\sigma^2}$
- **Pearson Correlation ($r$)**: Measures linear association between attendance and marks (`+0.70 to +1.00` Strong positive, `+0.30 to +0.69` Moderate positive, `-0.29 to +0.29` Weak linear, `-0.69 to -0.30` Moderate negative, `-1.00 to -0.70` Strong negative). *Correlation does not establish causation.*
- **Linear Regression Trend**: $y = mx + c$ fitted using `numpy.polyfit` across observed semesters (`R²` goodness of fit). *Fitted trend values are descriptive estimates across observed semesters only.*

---

## Installation & Execution (VS Code Terminal)

1. **Open the project folder in VS Code** (`File -> Open Folder...` -> `student-performance-analytics`).
2. **Create/activate the virtual environment** (if not already created):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **(Optional) Configure Google Gemini API Key**:
   Edit `.env` and set:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
   *(If left empty, the application automatically operates in Python Analytical Fallback Mode without errors.)*
5. **Run the Streamlit application**:
   ```powershell
   streamlit run app.py
   ```
6. **Run the automated test suite**:
   ```powershell
   pytest -v
   ```

---

## Test-Case Validation Table

| Test ID | Input / Scenario | Expected Result | Actual Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| TC-01 | Default `PS2_synthetic_student_performance.csv` | Loads 1,800 rows, 120 students, 3 semesters, 5 subjects | Loaded 1,800 rows, 120 students, 3 semesters, 5 subjects | PASS |
| TC-02 | Rows with missing `marks` or `student_id` | Rejected safely with accurate missing-value count | Rejected 2 rows, kept 1 valid row (`missing_values_rows=2`) | PASS |
| TC-03 | Duplicate `(student_id, semester, subject)` record | Duplicate removed, first occurrence retained | 1 duplicate removed, 2 valid rows retained | PASS |
| TC-04 | Marks `< 0`, `> 100`, or non-numeric (`"abc"`) | All 3 invalid rows rejected without replacement | 3 invalid rows rejected (`invalid_marks_rows=3`) | PASS |
| TC-05 | Attendance `< 0` or `> 100` | Out-of-range attendance rows rejected | 2 invalid rows rejected (`invalid_attendance_rows=2`) | PASS |
| TC-06 | Empty CSV or headers-only CSV | Graceful error message returned, no crash | Clear empty/zero-row error message returned | PASS |
| TC-07 | CSV with incorrect column names | Clear column mismatch error returned | Error listing missing required columns returned | PASS |
| TC-08 | `calculate_mean([10, 20, 30, 40])` and `[]` | Returns `25.0` and `0.0` | Returned `25.0` and `0.0` | PASS |
| TC-09 | `calculate_population_variance([10, 20, 30])` | Matches `np.var(..., ddof=0)` (`66.6667`) | Returned `66.6667` matching `ddof=0` | PASS |
| TC-10 | Positive & negative perfectly linear arrays | `r = +1.0` / `-1.0`, exact label + causation note | Returned `+1.0` / `-1.0` with causation disclaimer | PASS |
| TC-11 | Semesters `[1, 2, 3]` with marks `[60, 65, 70]` | `slope=5.0`, `intercept=55.0`, `R²=1.0`, Improving | Returned `slope=5.0`, `intercept=55.0`, `R²=1.0` | PASS |
| TC-12 | Student-semester combinations across thresholds | Correct High-Priority, Critical, Attendance, No Risk flags | All 4 categories classified accurately | PASS |
| TC-13 | Missing/empty `GEMINI_API_KEY` | Clean fallback summary returned, `is_ai_generated=False` | Validated 6-key JSON returned via Python fallback | PASS |
| TC-14 | Malformed JSON or incomplete keys from AI | Validation raises `ValueError`; app falls back safely | `ValueError` raised on bad JSON; fallback succeeded | PASS |
| TC-15 | CSV, At-Risk CSV, JSON, Overall & Student PDF exports | Non-empty valid CSV, JSON, and `%PDF` byte streams | All 5 export formats generated cleanly | PASS |
| TC-16 | New valid record entered (`stu002`, lower-case ID) | Accepted, ID normalised to `STU002`, subject matched to existing spelling | See `tests/test_data_entry.py` | Run `pytest` |
| TC-17 | Entered marks `150` or attendance `-5` | Rejected with reason, nothing stored | See `tests/test_data_entry.py` | Run `pytest` |
| TC-18 | Entered row with blank marks | Rejected as missing value | See `tests/test_data_entry.py` | Run `pytest` |
| TC-19 | Same student/semester/subject as existing record | Skipped by default; replaced when *Overwrite* is ticked | See `tests/test_data_entry.py` | Run `pytest` |
| TC-20 | Build new dataset from empty state | First valid record creates the dataset | See `tests/test_data_entry.py` | Run `pytest` |
| TC-21 | Added records saved and reloaded | Round-trip via `data/added_student_records.csv` | See `tests/test_data_entry.py` | Run `pytest` |

---

## Adding Student Data (How To)

1. Open **Student Data Entry** in the sidebar.
2. Choose the dataset mode in the sidebar:
   - **Existing dataset (add records)**: adds to the default CSV (or the CSV you uploaded). Records for the default dataset are saved in `data/added_student_records.csv`; the original CSV is untouched.
   - **New dataset (start from scratch)**: starts empty; enter students and download the result as CSV.
3. Use **Quick Entry**, **Single Record**, or **Bulk CSV Upload**. For a batch, download the CSV template, fill in `student_id`, `semester`, `subject`, `marks`, and `attendance_pct`, then upload and import it.
4. Rejected rows are shown with the reason; duplicates are skipped unless *Overwrite* is ticked.
5. Go to the Dashboard / At-Risk / Reports pages: everything recalculates with the new data.

---

## Faculty Demonstration Guide

1. **Start at Home / Dashboard**: Highlight the 1,800 records across 120 students, 3 semesters, and 5 subjects, then toggle sidebar Semester/Subject filters to prove all KPIs and 8 Plotly charts recalculate dynamically.
2. **Show Dataset Explorer**: Demonstrate the data-cleaning audit summary and show how uploading a flawed CSV safely rejects invalid rows without fabricating data.
3. **Walk Through Mathematical Analysis**: Present the explicit formulas (Mean, Population Variance `ddof=0`, Pearson `r` with the non-causation note, and Linear Regression `y = mx + c` with `slope = +2.11`, `R² = 0.9997`).
4. **Demonstrate Student & Risk Analytics**: Open *At-Risk Student Identification* to filter High-Priority (`STU053`, `STU110`, etc.) and Attendance Risk students, then open *Student Performance Analysis* to show a single student's isolated profile.
5. **Show AI & Fallback + Reports**: Demonstrate structured JSON generation (with Gemini if configured, or transparently labeled Python fallback) and download an Overall PDF Report and Individual Student PDF Report live.
