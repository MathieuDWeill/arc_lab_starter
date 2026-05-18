#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PM = ROOT / "project_memory"
SUB = ROOT / "submissions"

PROTECTED_DEFAULT = {
    "score": 5744.16,
    "zip": "submissions/best_5744_16_submission.zip",
    "sha256": "a0cdaa00209ac39fcb4edbdc42fe004a8153aca94ca6e1f030f9c4d08185147de2967ad76f8",
    "included_replacements": ["task070"],
}
PROTECTED_DEFAULT["sha256"] = "a0cdaa00209ac39fcb4edbdc42fe004a8153aca94ca6e1f030f9c4d081851186"


def sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def first_existing(paths: list[str]) -> Path | None:
    for item in paths:
        path = ROOT / item
        if path.exists():
            return path
    return None


REJECTED_OR_DONE_TASKS = {"task070", "task118", "task166", "task205"}


def extract_next_candidates_from_md(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text()
    rows: list[dict[str, str]] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| rank | task |"):
            in_table = True
            continue
        if in_table and line.startswith("|---"):
            continue
        if in_table:
            if not line.startswith("|"):
                break
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) < 8:
                continue
            task = parts[1].strip("`")
            if task in REJECTED_OR_DONE_TASKS:
                continue
            cost = re.sub(r"[^0-9]", "", parts[3])
            if not cost:
                continue
            rows.append({
                "task_id": task,
                "diagnostic": parts[2].strip("`"),
                "baseline_cost": cost,
                "block": parts[4].strip("`"),
                "weak_block": parts[5],
                "why": parts[6],
                "risk": parts[7],
                "source": str(path.relative_to(ROOT)),
            })
    return rows


def build_memory() -> dict[str, Any]:
    PM.mkdir(exist_ok=True)
    protected = read_json(SUB / "protected_best.json") or PROTECTED_DEFAULT
    protected_zip = ROOT / str(protected.get("zip", PROTECTED_DEFAULT["zip"]))
    root_zip = ROOT / "submission.zip"
    probes = read_csv(SUB / "kaggle_probe_results.csv")
    task070_report = read_csv(SUB / "task070_probe" / "candidate_report.csv")
    task166_report = read_csv(SUB / "task166_probe" / "candidate_report.csv")
    task118_report = read_csv(SUB / "task118_probe" / "candidate_report.csv")
    archive7_report = read_csv(SUB / "archive7_inline_probe" / "candidate_report.csv")
    next_candidates = []
    for rel in [
        "submissions/next_bbox_singleton_after_task166.md",
        "submissions/next_singleton_after_task070.md",
        "submissions/diagnostic_gap_filtered.md",
        "submissions/singleton_roi_report.md",
    ]:
        next_candidates.extend(extract_next_candidates_from_md(ROOT / rel))
    current = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "protected_best": protected,
        "protected_best_exists": protected_zip.exists(),
        "protected_best_sha_actual": sha256(protected_zip),
        "root_submission_exists": root_zip.exists(),
        "root_submission_sha": sha256(root_zip),
        "root_matches_protected": sha256(root_zip) == sha256(protected_zip) if root_zip.exists() and protected_zip.exists() else False,
        "known_positive": [
            {
                "task_id": "task070",
                "pattern": "specific-color bbox source, source-only recolor inside bbox, bool one-hot channel concat",
                "kaggle_score": 5744.16,
                "report": task070_report[0] if task070_report else {},
            }
        ],
        "kaggle_probes": probes,
        "local_reports": {
            "task166": task166_report[0] if task166_report else {},
            "task118": task118_report[0] if task118_report else {},
            "archive7_task205_inline": archive7_report[0] if archive7_report else {},
        },
        "next_candidates_from_reports": next_candidates[:20],
        "safety_rules": [
            "Do not submit to Kaggle automatically.",
            "Do not overwrite root submission.zip automatically.",
            "Do not overwrite protected best zips.",
            "Do not run pipeline_search automatically.",
            "Do not use public archive replacements without isolated Kaggle probes.",
            "Do not promote any candidate unless Kaggle probe improves score.",
            "Local exact + strict validation is necessary but not sufficient.",
        ],
    }
    return current


def write_current_state(state: dict[str, Any]) -> None:
    (PM / "current_state.json").write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    p = state["protected_best"]
    lines = [
        "# Current NeuroGolf State",
        "",
        f"- Updated: `{state['updated_at']}`",
        f"- Protected best score: `{p.get('score')}`",
        f"- Protected best zip: `{p.get('zip')}`",
        f"- Protected best SHA expected: `{p.get('sha256')}`",
        f"- Protected best SHA actual: `{state['protected_best_sha_actual']}`",
        f"- Root `submission.zip` SHA: `{state['root_submission_sha']}`",
        f"- Root matches protected: `{state['root_matches_protected']}`",
        f"- Included positive replacements: `{', '.join(p.get('included_replacements', []))}`",
        "",
        "## Known Positive",
        "",
        "- `task070`: specific marker-color bbox (`8`), recolor source `1 -> 3` inside bbox, bool one-hot output. Kaggle-confirmed best `5744.16`.",
        "",
        "## Recent Kaggle Probes",
        "",
    ]
    probes = state.get("kaggle_probes", [])
    if probes:
        lines.append("| task | score | decision | message |")
        lines.append("|---|---:|---|---|")
        for row in probes:
            lines.append(f"| `{row.get('task_id','')}` | {row.get('score','')} | {row.get('decision','')} | {row.get('message','')} |")
    else:
        lines.append("- No probe results recorded.")
    lines += [
        "",
        "## Safety Rules",
        "",
        *[f"- {rule}" for rule in state["safety_rules"]],
        "",
    ]
    (PM / "current_state.md").write_text("\n".join(lines))


def append_unique_section(path: Path, title: str, body: str) -> None:
    existing = path.read_text() if path.exists() else ""
    marker = f"## {title}"
    if marker in existing:
        return
    prefix = existing.rstrip() + "\n\n" if existing.strip() else "# Decisions Log\n\n"
    path.write_text(prefix + marker + "\n\n" + body.strip() + "\n")


def write_decisions_and_patterns(state: dict[str, Any]) -> None:
    append_unique_section(
        PM / "decisions_log.md",
        "Protected best 5744.16",
        "Promoted only after Kaggle confirmation: `task070` probe became the protected best. Root `submission.zip` should match `submissions/best_5744_16_submission.zip` during normal work.",
    )
    for row in state.get("kaggle_probes", []):
        title = f"Kaggle probe {row.get('task_id')} {row.get('score')}"
        append_unique_section(
            PM / "decisions_log.md",
            title,
            f"- Message: `{row.get('message')}`\n- Decision: `{row.get('decision')}`\n- Reason: {row.get('reason')}\n- SHA: `{row.get('sha256')}`",
        )
    failed_lines = [
        "# Failed Paths",
        "",
        "- Public archive local-cost swaps are unreliable; archive8 blend and isolated archive probes regressed.",
        "- archive7 raw probe scored `1128.42`; custom `golf` domain/function models are not Kaggle-safe as submitted.",
        "- archive7 `task205` Function inlining passed local exact + strict but scored `5731.88`; deprioritize archive7 conversions.",
        "- `task166` all-nonzero bbox fill passed local exact + strict but scored `5744.09`; avoid all-nonzero bbox variants unless exceptionally compelling.",
        "- `task118` was rejected before ONNX: changes require ambiguous object/line grouping, not a simple bbox recolor.",
        "- local_hunter fixed families found no replacements.",
        "- symmetry_completion was near-floor or no gain.",
        "- broad bbox_inside_overlay had no reusable exact low-risk variant.",
        "- full dedupe candidate regressed to `5743.35`.",
    ]
    (PM / "failed_paths.md").write_text("\n".join(failed_lines) + "\n")
    positive_lines = [
        "# Positive Patterns",
        "",
        "## task070 bbox/mask recolor",
        "",
        "- Kaggle-confirmed improvement to `5744.16`.",
        "- Specific bbox source color (`8`), source-only recolor (`1 -> 3`) inside full bbox.",
        "- All other pixels preserved.",
        "- Tiny bool one-hot output helped reduce memory and held up on Kaggle.",
        "- Best next candidates should be close to this shape: specific marker color, constant fill, no connected components, no public archive dependency.",
    ]
    (PM / "positive_patterns.md").write_text("\n".join(positive_lines) + "\n")
    active_lines = [
        "# Active Targets",
        "",
        "Generated from existing reports; ranking lives in `candidate_queue.csv`.",
        "",
    ]
    for item in state.get("next_candidates_from_reports", [])[:10]:
        active_lines.append(f"- `{item.get('task_id')}`: {item.get('diagnostic')} (cost `{item.get('baseline_cost')}`, risk: {item.get('risk')})")
    (PM / "active_targets.md").write_text("\n".join(active_lines) + "\n")


def ensure_static_docs() -> None:
    path = PM / "handoff_from_chatgpt.md"
    if not path.exists() or not path.read_text().strip():
        path.write_text("# Handoff From ChatGPT\n\nPaste ChatGPT's response here.\n")


def main() -> None:
    state = build_memory()
    write_current_state(state)
    write_decisions_and_patterns(state)
    ensure_static_docs()
    print(json.dumps({
        "protected_score": state["protected_best"].get("score"),
        "root_matches_protected": state["root_matches_protected"],
        "root_sha": state["root_submission_sha"],
        "protected_sha": state["protected_best_sha_actual"],
        "probe_count": len(state.get("kaggle_probes", [])),
    }, indent=2))


if __name__ == "__main__":
    main()
