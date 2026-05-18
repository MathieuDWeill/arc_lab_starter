#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PM = ROOT / "project_memory"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "update_project_memory.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "rank_next_candidates.py")], check=True)
    state = json.loads((PM / "current_state.json").read_text())
    queue = read_csv(PM / "candidate_queue.csv")
    top5 = queue[:5]
    lines = [
        "# NeuroGolf Handoff To ChatGPT",
        "",
        "You are helping choose the next safe, task-specific NeuroGolf probe. Do not suggest Kaggle submission automation, protected zip overwrites, public archive blends, pipeline_search, or broad refactors.",
        "",
        "## Current Best",
        "",
        f"- Score: `{state['protected_best'].get('score')}`",
        f"- Zip: `{state['protected_best'].get('zip')}`",
        f"- SHA: `{state['protected_best'].get('sha256')}`",
        "- Positive replacement: `task070` specific-color bbox/mask recolor, Kaggle-confirmed.",
        "",
        "## What We Learned",
        "",
        "- Local exact + strict validation is required but not sufficient.",
        "- Public archive swaps and archive7 Function inlining failed real Kaggle despite local positives.",
        "- `task166` all-nonzero bbox was local-positive but Kaggle-negative.",
        "- Avoid connected components, flood fill, ambiguous object logic, and archive conversions unless explicitly asked.",
        "- Prefer task070-like probes: specific marker-color bbox, source-only recolor, constant fill, bool one-hot output.",
        "",
        "## Recent Rejected Probes",
        "",
    ]
    probes = state.get("kaggle_probes", [])
    if probes:
        for row in probes[-5:]:
            lines.append(f"- `{row.get('task_id')}` scored `{row.get('score')}`: {row.get('reason')}")
    else:
        lines.append("- None recorded.")
    lines += ["", "## Top Candidate Queue", ""]
    for idx, row in enumerate(top5, 1):
        lines.append(f"{idx}. `{row['task_id']}`")
        lines.append(f"   - Family: {row['family']}")
        lines.append(f"   - Hypothesis: {row['rule_hypothesis']}")
        lines.append(f"   - Baseline cost: `{row['baseline_cost']}`")
        lines.append(f"   - Risk: {row['risk']}")
        lines.append(f"   - Prompt type: {row['suggested_prompt_type']}")
    lines += [
        "",
        "## Exact Question",
        "",
        "Pick exactly ONE next task-specific probe for Codex. Provide a short Codex prompt that starts with Python rule confirmation and includes stop conditions. The prompt must forbid submission, protected-best overwrites, pipeline_search, public archive replacements, broad search, and broad refactors.",
    ]
    text = "\n".join(lines)
    words = text.split()
    if len(words) > 2500:
        text = " ".join(words[:2500])
    out = PM / "handoff_to_chatgpt.md"
    out.write_text(text + "\n")
    print(out)


if __name__ == "__main__":
    main()
