from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORT_CANDIDATES = [ROOT / "submissions" / "report.csv", ROOT / "report.csv"]
CLUSTER_FILES = [
    ROOT / "submissions" / "overlay_families.csv",
    ROOT / "submissions" / "single_transition_overlay_analysis.csv",
    ROOT / "submissions" / "unsolved_clusters.csv",
]

PALETTE = {
    0: "#111827",
    1: "#2563eb",
    2: "#dc2626",
    3: "#16a34a",
    4: "#facc15",
    5: "#9ca3af",
    6: "#d946ef",
    7: "#f97316",
    8: "#06b6d4",
    9: "#7c3aed",
}


st.set_page_config(page_title="ARC Lab Dashboard", layout="wide")


@st.cache_data(show_spinner=False, ttl=5)
def read_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_task(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def best_report() -> tuple[Path | None, pd.DataFrame]:
    best_path = None
    best_df = pd.DataFrame()
    best_count = -1
    for path in REPORT_CANDIDATES:
        df = read_csv(str(path))
        if df.empty or "status" not in df.columns:
            continue
        count = int(((df["status"] == "ok") & df.get("file", pd.Series([""] * len(df))).fillna("").astype(str).ne("")).sum())
        if count > best_count:
            best_count = count
            best_path = path
            best_df = df
    return best_path, best_df


def solved_from_report(df: pd.DataFrame) -> set[str]:
    if df.empty or "task" not in df.columns or "status" not in df.columns:
        return set()
    files = df.get("file", pd.Series([""] * len(df))).fillna("").astype(str)
    return set(df.loc[(df["status"] == "ok") & files.ne(""), "task"].astype(str))


def auto_result_files() -> list[Path]:
    return sorted(SUBMISSIONS_DIR.glob("auto*/auto_search_results.csv"))


def live_status_files() -> list[Path]:
    return sorted(SUBMISSIONS_DIR.glob("auto*/live_status.json"))


def latest_live_status_file() -> Path | None:
    files = live_status_files()
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def read_json(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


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


def show_live_status(status: dict, status_path: Path | None) -> None:
    label, color, age = runner_state(status)
    total = int(status.get("total_tasks") or len(task_files()) or 0)
    completed = int(status.get("completed_tasks") or 0)
    elapsed = float(status.get("elapsed_time") or 0)
    candidates = int(status.get("candidates_tested") or 0)
    solved = int(status.get("solved_count") or 0)
    pct = (completed / total) if total else 0.0
    cps = candidates / elapsed if elapsed > 0 else 0.0
    eta = (elapsed / completed * (total - completed)) if completed and total >= completed else None
    current = status.get("current_task", "")
    family = status.get("current_family", "")
    latest = status.get("latest_solved_task", "")
    errors = status.get("recent_errors") or []

    st.markdown(
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
        f'background:{color};margin-right:8px;"></span>'
        f"<strong>{label}</strong> · heartbeat age: {fmt_seconds(age if age != float('inf') else 0)}"
        + (f" · {status_path.relative_to(ROOT)}" if status_path else ""),
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, max(0.0, pct)))
    row1 = st.columns(5)
    row1[0].metric("Current task", current or "n/a")
    row1[1].metric("Tasks completed", f"{completed}/{total}" if total else str(completed))
    row1[2].metric("Percent complete", f"{pct * 100:.1f}%")
    row1[3].metric("Candidates tested", f"{candidates:,}")
    row1[4].metric("Candidates/sec", f"{cps:.2f}")
    row2 = st.columns(5)
    row2[0].metric("Elapsed", fmt_seconds(elapsed))
    row2[1].metric("ETA", fmt_seconds(eta) if eta is not None else "n/a")
    row2[2].metric("Current family", family or "n/a")
    row2[3].metric("Solved this run", solved)
    row2[4].metric("Latest solved task", latest or "n/a")
    if errors:
        st.warning("\n".join(str(e) for e in errors[-5:]))


def read_auto_results() -> pd.DataFrame:
    frames = []
    for path in auto_result_files():
        df = read_csv(str(path))
        if df.empty:
            continue
        df = df.copy()
        df["run_dir"] = path.parent.name
        df["source_csv"] = str(path.relative_to(ROOT))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def zip_info() -> tuple[Path | None, int]:
    zips = [p for p in [ROOT / "submission.zip", SUBMISSIONS_DIR / "submission.zip", *SUBMISSIONS_DIR.glob("auto*/submission.zip")] if p.exists()]
    if not zips:
        return None, 0
    latest = max(zips, key=lambda p: p.stat().st_mtime)
    with zipfile.ZipFile(latest) as z:
        names = [name for name in z.namelist() if name.endswith(".onnx")]
    return latest, len(names)


def task_files() -> list[Path]:
    return sorted(DATA_DIR.glob("task*.json"))


def grid_html(grid: list[list[int]]) -> str:
    rows = []
    for row in grid:
        cells = []
        for value in row:
            color = PALETTE.get(int(value), "#000000")
            cells.append(
                f'<td title="{value}" style="width:18px;height:18px;background:{color};'
                'border:1px solid #ffffff22;text-align:center;font-size:9px;color:#fff;">'
                f"{value}</td>"
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return '<table style="border-collapse:collapse;margin:0 0 12px 0;">' + "".join(rows) + "</table>"


def show_pair(pair: dict, label: str) -> None:
    st.caption(label)
    left, right = st.columns(2)
    with left:
        st.markdown("Input")
        st.markdown(grid_html(pair.get("input", [])), unsafe_allow_html=True)
    with right:
        st.markdown("Output")
        st.markdown(grid_html(pair.get("output", [])), unsafe_allow_html=True)


def command_block(label: str, command: str) -> None:
    with st.expander(label, expanded=False):
        st.code(command, language="bash")


report_path, report_df = best_report()
auto_df = read_auto_results()
status_path = latest_live_status_file()
live_status = read_json(status_path)
report_solved = solved_from_report(report_df)
auto_solved = set()
if not auto_df.empty and "solved" in auto_df.columns and "task_id" in auto_df.columns:
    auto_solved = set(auto_df.loc[auto_df["solved"].astype(str).str.lower().eq("yes"), "task_id"].astype(str))

st.title("ARC Lab Dashboard")
components.html("<script>setTimeout(() => window.parent.location.reload(), 5000)</script>", height=0)

top = st.columns(4)
top[0].metric("Report solved", len(report_solved))
top[1].metric("Auto solved", len(auto_solved))
top[2].metric("Combined solved", len(report_solved | auto_solved))
zip_path, zip_count = zip_info()
top[3].metric("Latest ONNX files", zip_count)

if report_path:
    st.caption(f"Report: {report_path.relative_to(ROOT)}")
if zip_path:
    st.caption(f"Latest submission zip: {zip_path.relative_to(ROOT)}")

tab_overview, tab_monitor, tab_browser, tab_clusters, tab_commands = st.tabs(
    ["Overview", "Auto Search Monitor", "Task Browser", "Clusters", "Commands"]
)

with tab_overview:
    st.subheader("Submission")
    if zip_path:
        st.write({"zip_path": str(zip_path.relative_to(ROOT)), "onnx_files": zip_count})
    else:
        st.warning("No submission zip found.")

    if not report_df.empty:
        cols = [c for c in ["task", "file", "rule", "status", "reason"] if c in report_df.columns]
        st.dataframe(report_df[cols], width="stretch", height=360)
    else:
        st.info("No report.csv found.")

with tab_monitor:
    st.subheader("Live Auto Search Monitor")
    show_live_status(live_status, status_path)
    st.caption("This page auto-refreshes every 5 seconds while auto_search is running.")
    if auto_df.empty:
        st.info("No submissions/auto*/auto_search_results.csv files found.")
    else:
        solved_rows = auto_df[auto_df["solved"].astype(str).str.lower().eq("yes")] if "solved" in auto_df.columns else pd.DataFrame()
        c1, c2, c3 = st.columns(3)
        c1.metric("Auto result rows", len(auto_df))
        c2.metric("Solved rows", len(solved_rows))
        c3.metric("Run dirs", auto_df["run_dir"].nunique() if "run_dir" in auto_df.columns else 0)

        st.markdown("New solved tasks")
        solved_cols = [c for c in ["task_id", "rule", "onnx_size", "reason", "run_dir"] if c in solved_rows.columns]
        st.dataframe(solved_rows[solved_cols].drop_duplicates(), width="stretch", height=220)

        left, right = st.columns(2)
        with left:
            st.markdown("Candidate / rule counts")
            if "rule" in auto_df.columns:
                counts = auto_df["rule"].fillna("").replace("", "unsolved").value_counts().rename_axis("rule").reset_index(name="count")
                st.dataframe(counts, width="stretch", height=260)
        with right:
            st.markdown("Rejection reasons")
            if "reason" in auto_df.columns:
                rejects = auto_df.loc[auto_df.get("solved", "").astype(str).str.lower().ne("yes"), "reason"].fillna("unknown")
                rej_df = rejects.value_counts().rename_axis("reason").reset_index(name="count")
                st.dataframe(rej_df, width="stretch", height=260)

        st.markdown("Raw auto_search rows")
        st.dataframe(auto_df, width="stretch", height=300)

with tab_browser:
    st.subheader("Task Browser")
    files = task_files()
    if not files:
        st.warning("No data/task*.json files found.")
    else:
        ids = [p.stem for p in files]
        selected = st.selectbox("Task id", ids)
        max_pairs = st.number_input("Pairs per split", min_value=1, max_value=20, value=3, step=1)
        task_path = DATA_DIR / f"{selected}.json"
        task = read_task(str(task_path))

        if not report_df.empty and "task" in report_df.columns:
            row = report_df[report_df["task"].astype(str).eq(selected)]
            if not row.empty:
                fields = [c for c in ["status", "rule", "reason", "diagnostic_rule", "why_not_exported"] if c in row.columns]
                st.write(row.iloc[0][fields].to_dict())

        for part in ["train", "test", "arc-gen"]:
            pairs = task.get(part, [])
            if not pairs:
                continue
            st.markdown(f"### {part}")
            for idx, pair in enumerate(pairs[: int(max_pairs)]):
                show_pair(pair, f"{part} pair {idx}")
            if len(pairs) > int(max_pairs):
                st.caption(f"{len(pairs) - int(max_pairs)} more {part} pairs hidden.")

with tab_clusters:
    st.subheader("Unsolved Cluster Summaries")
    for path in CLUSTER_FILES:
        st.markdown(f"### {path.name}")
        df = read_csv(str(path))
        if df.empty:
            st.info(f"{path.relative_to(ROOT)} not found or empty.")
            continue
        st.dataframe(df, width="stretch", height=320)

with tab_commands:
    st.subheader("Copy-paste Commands")
    command_block(
        "Run auto_search local_recolor / pattern3x3",
        ".venv/bin/python -m arc_lab.auto_search data --time-limit-minutes 20 "
        "--max-candidates-per-task 2000 --resume --out-dir submissions/auto "
        "--report submissions/report.csv --families local_recolor,pattern3x3 --beam-size 2000",
    )
    command_block(
        "Run long auto_search",
        ".venv/bin/python -m arc_lab.auto_search data --time-limit-minutes 360 "
        "--max-candidates-per-task 5000 --resume --out-dir submissions/auto "
        "--report submissions/report.csv --beam-size 5000",
    )
    command_block(
        "Rebuild submission.zip",
        ".venv/bin/python -m arc_lab.make_submission data "
        "--out submissions/submission.zip --report submissions/report.csv",
    )
    command_block(
        "Submit to Kaggle",
        'kaggle competitions submit -c neurogolf-2026 -f submissions/submission.zip -m "arc_lab submission"',
    )
