#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "submissions/local_agent_overnight"
OUT_PATH = OUT_DIR / "agent_brief.md"

PROTECTED_BEST = ROOT / "submissions/best_5743_35_submission.zip"
PROTECTED_SHA = "f067ec09f1f2c6fd6002ee573c0018f06105ada2b1dfa67b14cbf74ad3d0c4b3"
PROTECTED_SCORE = "5743.35"


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(errors="replace")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def md_table_from_rows(headers: list[str], rows: list[list[str]], limit: int | None = None) -> list[str]:
    rows = rows[:limit] if limit is not None else rows
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(cell).replace("\n", " ") for cell in row) + " |")
    return out


def extract_markdown_table(text: str, heading: str | None = None) -> list[str]:
    lines = text.splitlines()
    if heading:
        start = next((i for i, line in enumerate(lines) if heading in line), -1)
        if start >= 0:
            lines = lines[start + 1 :]
    table: list[str] = []
    in_table = False
    for line in lines:
        if line.strip().startswith("|"):
            table.append(line)
            in_table = True
        elif in_table:
            break
    return table


def summarize_block_scores(lines: list[str]) -> list[str]:
    text = read_text(ROOT / "submissions/block_ablation/block_scores.md")
    table = extract_markdown_table(text)
    lines.append("## Block Gaps")
    if table:
        lines.extend(table)
        lines.append("")
        lines.append("Interpretation: block 00 is the largest known deficit versus Andrey (-26.24), followed by blocks 03, 02, 08, and 09. Block 06/07 are already roughly competitive or ahead by this estimate.")
    else:
        lines.append("- `block_scores.md` not found.")
    lines.append("")


def summarize_priority_tasks(lines: list[str]) -> None:
    rows = read_csv(ROOT / "submissions/rule_coverage_report.csv")
    if rows:
        rows.sort(key=lambda r: float(r.get("priority_rank") or 9999))
        top = rows[:30]
        lines.append("## Top 30 Priority Tasks")
        lines.extend(
            md_table_from_rows(
                ["rank", "task", "block", "valid", "score", "cost", "family", "candidate", "diagnostic"],
                [
                    [
                        r.get("priority_rank", ""),
                        r.get("task_id", ""),
                        r.get("block_id", ""),
                        r.get("baseline_validates_train_test_arcgen", ""),
                        r.get("baseline_estimated_score", ""),
                        r.get("baseline_cost", ""),
                        r.get("known_arc_lab_rule_family") or r.get("likely_family_from_reports", ""),
                        r.get("generated_onnx_candidate_exists", ""),
                        r.get("diagnostic_python_solution_exists", ""),
                    ]
                    for r in top
                ],
            )
        )
        lines.append("")
        family_counts = Counter((r.get("known_arc_lab_rule_family") or r.get("likely_family_from_reports") or "unknown") for r in top)
        block_counts = Counter(r.get("block_id", "") for r in top)
        lines.append("Priority concentration:")
        lines.append("- Blocks: " + ", ".join(f"{k}:{v}" for k, v in sorted(block_counts.items())))
        lines.append("- Families/signals: " + ", ".join(f"{k}:{v}" for k, v in family_counts.most_common(10)))
    else:
        summary = read_text(ROOT / "submissions/rule_coverage_summary.md")
        table = extract_markdown_table(summary, "Top 20 Priority Tasks")
        lines.append("## Top Priority Tasks")
        lines.extend(table or ["- No rule coverage report found."])
    lines.append("")


def summarize_local_hunter(lines: list[str]) -> None:
    progress = read_text(ROOT / "submissions/local_hunter_8h/progress.md")
    candidates = read_csv(ROOT / "submissions/local_hunter_8h/candidates.csv")
    rejected = read_csv(ROOT / "submissions/local_hunter_8h/rejected.csv")

    lines.append("## Local Hunter Stats")
    for pattern in [
        r"- completed:.*",
        r"- replacements:.*",
        r"- candidates tested:.*",
        r"- train hits:.*",
    ]:
        match = re.search(pattern, progress)
        if match:
            lines.append(match.group(0))
    if not progress:
        lines.append("- local_hunter progress not found.")

    if candidates:
        family_counts = Counter(r.get("family", "") for r in candidates)
        strict_hits = sum(1 for r in candidates if r.get("strict_ok", "").lower() == "true")
        positive = [r for r in candidates if (r.get("score_delta") or "").strip()]
        positive = [r for r in positive if float(r.get("score_delta") or 0) > 0]
        lines.append(f"- candidate rows: {len(candidates)}")
        lines.append(f"- strict candidate rows: {strict_hits}")
        lines.append(f"- locally positive candidate rows: {len(positive)}")
        lines.append("- candidate families: " + ", ".join(f"{k}:{v}" for k, v in family_counts.most_common(10)))

    if rejected:
        stage_counts = Counter(r.get("stage", "") for r in rejected)
        reason_counts = Counter(r.get("reason", "") for r in rejected)
        task_counts = Counter(r.get("task_id", "") for r in rejected)
        lines.append("- rejection stages: " + ", ".join(f"{k}:{v}" for k, v in stage_counts.most_common(10)))
        lines.append("- top rejection reasons:")
        for reason, count in reason_counts.most_common(10):
            lines.append(f"  - {count}x `{reason[:160]}`")
        lines.append("- most rejected tasks: " + ", ".join(f"{k}:{v}" for k, v in task_counts.most_common(15)))
    lines.append("")


def summarize_kaggle_probes(lines: list[str]) -> None:
    rows = read_csv(ROOT / "submissions/replacement_probes/kaggle_probe_results.csv")
    lines.append("## Kaggle Probe Results")
    if not rows:
        lines.append("- No isolated probe results found.")
        lines.append("")
        return
    lowered = [r for r in rows if r.get("decision") == "reject"]
    neutral = [r for r in rows if r.get("decision") != "reject"]
    lines.append("Local-positive replacements that lowered public score:")
    for r in lowered:
        lines.append(
            f"- {r.get('task')} from {r.get('source')}: local_delta={r.get('local_delta')}, "
            f"public_score={r.get('public_score')}, public_delta={r.get('public_delta_vs_best')}"
        )
    if neutral:
        lines.append("Neutral probes:")
        for r in neutral:
            lines.append(
                f"- {r.get('task')} from {r.get('source')}: local_delta={r.get('local_delta')}, "
                f"public_score={r.get('public_score')}, decision={r.get('decision')}"
            )
    lines.append("Lesson: do not promote public-bundle replacements on local cost alone, especially when ops/memory structure changes substantially.")
    lines.append("")


def summarize_archive_lessons(lines: list[str]) -> None:
    text = read_text(ROOT / "submissions/multi_archive_summary.md")
    lines.append("## Archive And Multi-Source Lessons")
    if text:
        selected = False
        for line in text.splitlines():
            if line.startswith("Sources evaluated:") or line.startswith("Total estimated score delta:") or line.startswith("Full 400-ONNX strict validation passed:"):
                lines.append(f"- {line}")
            if line.startswith("| task | source | delta |"):
                selected = True
                lines.append("")
                lines.append("Local-selected replacements from multi-archive evaluator:")
            if selected and line.startswith("|"):
                lines.append(line)
        lines.append("")
    else:
        lines.append("- No multi_archive_summary.md found.")
    lines.append("- archive8 strict per-task blend was locally positive but scored worse on Kaggle (`5692.56` reported by user).")
    lines.append("- archive7 raw custom-domain probe scored very poorly (`1128.42` reported by user).")
    lines.append("- Isolated probes of archive_1/archive_3 candidates mostly failed public LB despite strict local validation.")
    lines.append("- Treat local oracle as a filter, not a promotion criterion, for externally sourced ONNX.")
    lines.append("")


def summarize_recommended_constraints(lines: list[str]) -> None:
    lines.append("## Recommended Constraints For Tomorrow")
    lines.append(f"- Protected best score: `{PROTECTED_SCORE}`.")
    lines.append(f"- Protected best SHA: `{PROTECTED_SHA}`.")
    lines.append(f"- Protected best path: `{PROTECTED_BEST.relative_to(ROOT)}`.")
    lines.append("- Do not overwrite root `submission.zip` during research.")
    lines.append("- Do not edit or replace `submissions/best_5743_35_submission.zip`.")
    lines.append("- Do not submit to Kaggle from local agent.")
    lines.append("- Do not run `pipeline_search` or broad all-task searches.")
    lines.append("- Do not trust local estimated score for public model swaps unless isolated Kaggle probe confirms gain.")
    lines.append("- Prefer one family, a few exact task ids, Python diagnosis first, then small exporter only if static and cheap.")
    lines.append("- Stop if candidate only improves local cost but changes public-bundle model structure without a symbolic explanation.")
    lines.append("- Strongest target area from block drilling remains block 00, but avoid repeated blind attempts on unclear tasks.")
    lines.append("")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# ARC Lab Local Agent Brief",
        "",
        "This brief is intentionally compact. It is the only report context the small-context local agent should read.",
        "",
    ]
    summarize_block_scores(lines)
    summarize_priority_tasks(lines)
    summarize_local_hunter(lines)
    summarize_kaggle_probes(lines)
    summarize_archive_lessons(lines)
    summarize_recommended_constraints(lines)

    text = "\n".join(lines).strip() + "\n"
    words = len(text.split())
    if words > 8000:
        raise SystemExit(f"agent_brief.md too large: {words} words")
    OUT_PATH.write_text(text)
    print(f"brief_path={OUT_PATH}")
    print(f"bytes={OUT_PATH.stat().st_size}")
    print(f"words={words}")


if __name__ == "__main__":
    main()
