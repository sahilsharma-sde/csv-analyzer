# CSV Auto-Analyzer

Upload a CSV or Excel file and get column types, statistics, outlier/duplicate/missing-data checks, correlations and
interactive charts. Files are processed in memory and never saved.

Stack: Python, FastAPI, Uvicorn, pandas, NumPy, openpyxl (Excel), Chart.js (bundled in static/vendor), plain HTML/CSS/JS.

## Run locally
    pip install -r requirements.txt
    uvicorn app.main:app --reload        # http://127.0.0.1:8000

## Limits (app/analyzer.py)
MAX_BYTES 5 MB, MAX_ROWS 50,000, MAX_COLS 60. Larger files are rejected or truncated with a notice.

## Deploy on Render
Repo root must contain app/, static/, data/, requirements.txt and render.yaml. Render > New > Blueprint > pick the repo.

## Notes
- data/sample_course_enrollments.csv is synthetic demo data (not real ADMEC records).
- Correlations use Spearman rank correlation so a few extreme values do not hide real links.
