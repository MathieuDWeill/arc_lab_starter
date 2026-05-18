#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PM = ROOT / "project_memory"
SUB = ROOT / "submissions"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def parse_int(value: str) -> int:
    try:
        return int(float(value))
    except Exception:
        return 0


def add_candidate(cands: dict[str, dict[str, str]], row: dict[str, str]) -> None:
    tid = row["task_id"]
    old = cands.get(tid)
    if old is None or float(row.get("rank_score", 0)) > float(old.get("rank_score", 0)):
        cands[tid] = row


def from_bbox_variant(cands: dict[str, dict[str, str]]) -> None:
    for row in read_csv(SUB / "bbox_inside_overlay" / "variant_groups.csv"):
        tid = row.get("task_id", "")
        if tid in {"task070", "task166", "task118"}:
            continue
        cost = parse_int(row.get("baseline_cost", "0"))
        if cost <= 0:
            continue
        variant = row.get("variant") or "bbox_inside_overlay"
        weak = row.get("weak_block") == "True"
        simple_exact = row.get("simple_exact") == "yes"
        is_specific = row.get("bbox_source") == "specific"
        is_nonzero = row.get("bbox_source") == "nonzero"
        source_to_target = row.get("source_to_target", "")
        src = source_to_target.split("->")[0] if "->" in source_to_target else ""
        score = 0.0
        score += min(cost / 1000.0, 140.0)
        if cost > 50000:
            score += 30
        if weak:
            score += 25
        if simple_exact:
            score += 40
        if is_specific:
            score += 55
        if src not in {"", "0"}:
            score += 20
        if is_nonzero:
            score -= 60
        if "no_simple" in variant:
            score -= 25
        risk = "low" if simple_exact and is_specific else "medium"
        if is_nonzero:
            risk = "high: all-nonzero bbox underperformed on task166"
        if "no_simple" in variant:
            risk = "high: diagnostic broad label, needs Python confirmation"
        add_candidate(cands, {
            "task_id": tid,
            "family": "bbox_inside_overlay",
            "rule_hypothesis": variant if simple_exact else f"{source_to_target} inside bbox-like mask; confirm exact rule first",
            "baseline_cost": str(cost),
            "expected_gain": f"{max(0.0, 25.0 - __import__('math').log(max(1, min(cost, 45000))) - (25.0 - __import__('math').log(max(1, cost)))):.3f}",
            "risk": risk,
            "suggested_prompt_type": "task-specific bbox/mask probe",
            "rank_score": f"{score:.3f}",
            "source": "submissions/bbox_inside_overlay/variant_groups.csv",
        })


def from_next_markdown(cands: dict[str, dict[str, str]]) -> None:
    for rel in ["next_bbox_singleton_after_task166.md", "next_singleton_after_task070.md"]:
        path = SUB / rel
        if not path.exists():
            continue
        in_table = False
        for line in path.read_text().splitlines():
            if line.startswith("| rank | task |"):
                in_table = True
                continue
            if in_table and line.startswith("|---"):
                continue
            if in_table:
                if not line.startswith("|"):
                    break
                parts = [p.strip() for p in line.strip("|").split("|")]
                if len(parts) < 7:
                    continue
                tid = parts[1].strip("`")
                if tid in {"task070", "task166", "task118"}:
                    continue
                cost = parse_int(parts[3])
                score = 95 + min(cost / 1500.0, 80)
                if "specific" in parts[2] or "source-only" in parts[6]:
                    score += 25
                if "connected components" in parts[-1] or "flood fill" in parts[-1]:
                    score -= 15
                add_candidate(cands, {
                    "task_id": tid,
                    "family": "bbox_or_mask_singleton",
                    "rule_hypothesis": parts[2].strip("`"),
                    "baseline_cost": str(cost),
                    "expected_gain": "",
                    "risk": parts[-1],
                    "suggested_prompt_type": "confirm-first task-specific probe",
                    "rank_score": f"{score:.3f}",
                    "source": f"submissions/{rel}",
                })


def demote_failed_patterns(rows: list[dict[str, str]]) -> None:
    for row in rows:
        hyp = (row.get("rule_hypothesis", "") + " " + row.get("family", "")).lower()
        score = float(row.get("rank_score", "0") or 0)
        if "archive7" in hyp or "golf" in hyp or "function" in hyp:
            score -= 200
            row["risk"] = "blocked: archive/custom function path failed Kaggle"
        if "all-nonzero" in hyp or "nonzero:" in hyp:
            score -= 75
        if "symmetry" in hyp or "near-floor" in hyp:
            score -= 60
        if "flood" in hyp or "connected" in row.get("risk", "").lower():
            score -= 35
        row["rank_score"] = f"{score:.3f}"


def main() -> None:
    PM.mkdir(exist_ok=True)
    # Make script standalone but keep memory fresh when possible.
    if not (PM / "current_state.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "update_project_memory.py")], check=False)
    cands: dict[str, dict[str, str]] = {}
    from_bbox_variant(cands)
    from_next_markdown(cands)
    rows = list(cands.values())
    demote_failed_patterns(rows)
    rows.sort(key=lambda r: float(r.get("rank_score", "0") or 0), reverse=True)
    rows = rows[:20]
    fields = ["task_id", "family", "rule_hypothesis", "baseline_cost", "expected_gain", "risk", "suggested_prompt_type", "rank_score", "source"]
    with (PM / "candidate_queue.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"candidate_count": len(rows), "top5": rows[:5]}, indent=2))


if __name__ == "__main__":
    main()
