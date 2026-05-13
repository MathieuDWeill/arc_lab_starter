from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).parent
SUBMISSIONS_DIR = ROOT / "submissions"
AUTO_DIR = SUBMISSIONS_DIR / "auto"


st.set_page_config(page_title="ARC Lab Auto Search Status", layout="wide")
st.title("ARC Lab Auto Search Status")
components.html("<script>setTimeout(() => window.parent.location.reload(), 5000)</script>", height=0)


def latest_live_status_file() -> Path | None:
    files = sorted(SUBMISSIONS_DIR.glob("auto*/live_status.json"))
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def read_json(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def read_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def parse_time(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def fmt_seconds(seconds: float | int | None) -> str:
    seconds = max(0, int(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def runner_state(status: dict) -> tuple[str, str, float]:
    last = parse_time(str(status.get("last_update_time", "")))
    if not last:
        return "No heartbeat", "#6b7280", float("inf")
    age = (datetime.now(timezone.utc) - last).total_seconds()
    if age < 30:
        return "Alive", "#16a34a", age
    if age < 120:
        return "Stale", "#f97316", age
    return "Offline", "#dc2626", age


status_path = latest_live_status_file()
status = read_json(status_path)
results_path = status_path.parent / "auto_search_results.csv" if status_path else AUTO_DIR / "auto_search_results.csv"
results = read_results(results_path)

elapsed = float(status.get("elapsed_time") or 0)
candidates = int(status.get("candidates_tested") or 0)
total = int(status.get("total_tasks") or 0)
completed = int(status.get("completed_tasks") or 0)
solved = int(status.get("solved_count") or 0)
percent = completed / total if total else 0.0
candidates_per_sec = candidates / elapsed if elapsed > 0 else 0.0
eta = elapsed / completed * (total - completed) if completed and total >= completed else None
errors = status.get("recent_errors") or []
solved_rows = results[results["solved"].astype(str).str.lower().eq("yes")] if not results.empty and "solved" in results.columns else pd.DataFrame()

label, color, age = runner_state(status)
st.markdown(
    f'<span style="display:inline-block;width:14px;height:14px;border-radius:50%;'
    f'background:{color};margin-right:8px;"></span>'
    f"<strong>{label}</strong> · heartbeat age: {fmt_seconds(age if age != float('inf') else 0)}"
    + (f" · {status_path.relative_to(ROOT)}" if status_path else ""),
    unsafe_allow_html=True,
)
st.progress(min(1.0, max(0.0, percent)))

row1 = st.columns(5)
row1[0].metric("Current task", status.get("current_task", "n/a"))
row1[1].metric("Tasks completed", f"{completed}/{total}" if total else str(completed))
row1[2].metric("Percent complete", f"{percent * 100:.1f}%")
row1[3].metric("Candidates tested", f"{candidates:,}")
row1[4].metric("Candidates/sec", f"{candidates_per_sec:.2f}")

row2 = st.columns(5)
row2[0].metric("Elapsed", fmt_seconds(elapsed))
row2[1].metric("ETA", fmt_seconds(eta) if eta is not None else "n/a")
row2[2].metric("Current family", status.get("current_family", "") or "n/a")
row2[3].metric("Solved this run", solved)
row2[4].metric("Latest solved task", status.get("latest_solved_task", "") or "n/a")

st.caption(f"Last update: {status.get('last_update_time', 'unknown')}")
st.write({
    "latest_solved_onnx": status.get("latest_solved_onnx", ""),
    "results_csv": str(results_path.relative_to(ROOT)) if results_path.exists() else "",
})

left, right = st.columns(2)
with left:
    st.subheader("Candidate Counts")
    candidate_counts = status.get("candidate_counts") or {}
    st.dataframe(pd.DataFrame(candidate_counts.items(), columns=["family", "count"]), width="stretch", height=260)

with right:
    st.subheader("Rejection Reasons")
    rejection_reasons = status.get("rejection_reasons") or {}
    st.dataframe(pd.DataFrame(rejection_reasons.items(), columns=["reason", "count"]), width="stretch", height=260)

st.subheader("Recent Errors")
st.dataframe(pd.DataFrame({"error": errors}), width="stretch", height=220)

st.subheader("Latest Solved ONNX")
if solved_rows.empty:
    st.info("No solved rows yet.")
else:
    cols = [c for c in ["task_id", "rule", "onnx_path", "onnx_size", "reason", "elapsed_seconds"] if c in solved_rows.columns]
    st.dataframe(solved_rows[cols].tail(20), width="stretch", height=320)
