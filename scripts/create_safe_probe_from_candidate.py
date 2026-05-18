#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from arc_lab.kaggle_strict_validate import strict_validate_zip, validate_model


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a one-task isolated probe zip safely. Never submits or promotes.")
    ap.add_argument("--task-id", required=True, help="task id like task070")
    ap.add_argument("--candidate-onnx", required=True)
    ap.add_argument("--protected-best", default="submissions/best_5744_16_submission.zip")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="submissions/probes_manual")
    args = ap.parse_args()
    task_id = args.task_id if args.task_id.startswith("task") else f"task{int(args.task_id):03d}"
    candidate = Path(args.candidate_onnx)
    protected = Path(args.protected_best)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_path = data_dir / f"{task_id}.json"
    if not candidate.exists():
        raise SystemExit(f"candidate missing: {candidate}")
    if not protected.exists():
        raise SystemExit(f"protected best missing: {protected}")
    if not task_path.exists():
        raise SystemExit(f"task data missing: {task_path}")
    single = validate_model(candidate, task_path, max_opset=20, max_ir=10)
    if not single.ok:
        raise SystemExit(f"candidate strict validation failed: {';'.join(single.reasons)}")
    raw = out_dir / f"probe_{task_id}_raw.zip"
    final = out_dir / f"probe_{task_id}.zip"
    report = out_dir / f"probe_{task_id}_strict_report.csv"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with zipfile.ZipFile(protected) as z:
            z.extractall(tmp)
        shutil.copy2(candidate, tmp / f"{task_id}.onnx")
        with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i in range(1, 401):
                name = f"task{i:03d}.onnx"
                z.write(tmp / name, arcname=name)
    summary = strict_validate_zip(raw, data_dir, final, report, fallback_zip=None, max_opset=20, max_ir=10)
    ok = summary.get("input_count") == 400 and summary.get("fixed_count") == 400 and not summary.get("failing") and not summary.get("removed")
    if not ok:
        raise SystemExit(f"full probe strict validation failed: {summary}")
    raw.unlink(missing_ok=True)
    manifest = {
        "task_id": task_id,
        "candidate_onnx": str(candidate),
        "protected_best": str(protected),
        "probe_zip": str(final),
        "probe_sha256": sha256(final),
        "strict_report": str(report),
        "summary": summary,
    }
    (out_dir / f"probe_{task_id}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
