#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PM = ROOT / "project_memory"


def extract_fenced(text: str, hint: str) -> str:
    blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\n(.*?)```", text, flags=re.S)
    if not blocks:
        return ""
    if hint == "commands":
        for block in blocks:
            if any(cmd in block for cmd in ["python ", "bash ", "./", "cp ", "kaggle "]):
                return block.strip() + "\n"
    return blocks[0].strip() + "\n"


def strip_forbidden_commands(commands: str) -> str:
    safe = []
    for line in commands.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            safe.append(line)
            continue
        if "kaggle competitions submit" in stripped:
            safe.append(f"# BLOCKED: {line}")
        elif re.search(r"\bcp\b.*\bsubmission\\.zip\b", stripped):
            safe.append(f"# BLOCKED unless --allow-submission-zip: {line}")
        elif "pipeline_search" in stripped:
            safe.append(f"# BLOCKED: {line}")
        else:
            safe.append(line)
    return "\n".join(safe).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="Execute extracted safe commands. Dangerous commands remain blocked.")
    ap.add_argument("--allow-submission-zip", action="store_true", help="Allow root submission.zip overwrite commands when executing.")
    args = ap.parse_args()
    PM.mkdir(exist_ok=True)
    prompts = PM / "prompts"
    prompts.mkdir(exist_ok=True)
    source = PM / "handoff_from_chatgpt.md"
    text = source.read_text() if source.exists() else ""
    prompt = extract_fenced(text, "prompt") or text.strip()
    commands = strip_forbidden_commands(extract_fenced(text, "commands"))
    (prompts / "next_codex_prompt.txt").write_text(prompt.strip() + "\n")
    (prompts / "next_commands.sh").write_text(commands)
    (prompts / "next_commands.sh").chmod(0o755)
    decision = PM / "decisions_log.md"
    existing = decision.read_text() if decision.exists() else "# Decisions Log\n"
    entry = (
        f"\n## ChatGPT handoff applied {datetime.now(timezone.utc).isoformat()}\n\n"
        f"- Source: `project_memory/handoff_from_chatgpt.md`\n"
        f"- Prompt extracted: `project_memory/prompts/next_codex_prompt.txt`\n"
        f"- Commands extracted: `project_memory/prompts/next_commands.sh`\n"
        f"- Executed: `{args.execute}`\n"
    )
    decision.write_text(existing.rstrip() + "\n" + entry)
    if args.execute:
        exec_commands = commands
        if not args.allow_submission_zip:
            exec_commands = "\n".join(line for line in commands.splitlines() if "submission.zip" not in line)
        subprocess.run(["bash", "-lc", exec_commands], cwd=ROOT, check=False)
    print(prompts / "next_codex_prompt.txt")


if __name__ == "__main__":
    main()
