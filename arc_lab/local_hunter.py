from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from arc_lab.auto_search import (
    ALL_FAMILIES,
    EXPORTABLE_KINDS,
    GENERATOR_FUNCS,
    _candidate_stream,
    _safe_export_and_validate,
)
from arc_lab.io import load_task
from arc_lab.kaggle_strict_validate import validate_model
from arc_lab.local_cost_oracle import score_path
from arc_lab.rules import FINDERS


WEAK_BLOCKS = {"00", "03", "02", "08", "09"}
DEFAULT_FAMILIES = [
    "existing",
    "local_recolor",
    "pattern3x3",
    "bbox_fill",
    "line_extension",
    "crop_pad",
    "symmetry_completion",
    "flood_fill_regions",
    "scale_repeat",
]


def _safe_existing_candidates(task: dict) -> Iterable:
    for finder in FINDERS:
        try:
            candidate = finder(task)
        except Exception:
            continue
        if candidate:
            yield candidate


GENERATOR_FUNCS["existing"] = _safe_existing_candidates

CANDIDATE_FIELDS = [
    "task_id",
    "priority",
    "family",
    "rule",
    "params",
    "onnx_path",
    "candidate_cost",
    "candidate_score",
    "candidate_size",
    "baseline_cost",
    "baseline_score",
    "score_delta",
    "strict_ok",
    "reason",
    "elapsed_seconds",
]

REPLACEMENT_FIELDS = [
    "task_id",
    "priority",
    "family",
    "rule",
    "onnx_path",
    "baseline_cost",
    "candidate_cost",
    "baseline_score",
    "candidate_score",
    "score_delta",
    "reason",
]

REJECTED_FIELDS = [
    "task_id",
    "priority",
    "family",
    "rule",
    "stage",
    "baseline_cost",
    "candidate_cost",
    "baseline_score",
    "candidate_score",
    "reason",
    "elapsed_seconds",
]


@dataclass(frozen=True)
class TaskPriority:
    task_id: str
    priority: float
    reasons: str


def _atomic_write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def _as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "ok"}


def _task_num(task_id: str) -> int:
    return int(task_id.removeprefix("task"))


def _block_id(task_id: str) -> str:
    return f"{(_task_num(task_id) - 1) // 40:02d}"


def _extract_baseline(baseline_zip: Path, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    with zipfile.ZipFile(baseline_zip) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if not name.startswith("task") or not name.endswith(".onnx"):
                continue
            task_id = Path(name).stem
            dst = out_dir / name
            dst.write_bytes(z.read(info.filename))
            files[task_id] = dst
    return files


def _baseline_stats(baseline_dir: Path, data_dir: Path, out_path: Path) -> dict[str, dict]:
    cached = _read_csv(out_path)
    if cached:
        return {row["task_id"]: row for row in cached if row.get("task_id")}
    rows: list[dict] = []
    for model_path in sorted(baseline_dir.glob("task*.onnx")):
        task_id = model_path.stem
        task_path = data_dir / f"{task_id}.json"
        stats = score_path(model_path, task_path if task_path.exists() else None)
        rows.append(
            {
                "task_id": task_id,
                "baseline_cost": stats.cost,
                "baseline_score": f"{stats.estimated_score:.6f}",
                "baseline_valid": str(bool(stats.valid)).lower(),
                "baseline_reason": stats.reason,
                "baseline_ops": stats.ops,
                "baseline_size": stats.size_bytes,
                "baseline_nodes": stats.nodes,
            }
        )
    _atomic_write_rows(
        out_path,
        rows,
        [
            "task_id",
            "baseline_cost",
            "baseline_score",
            "baseline_valid",
            "baseline_reason",
            "baseline_ops",
            "baseline_size",
            "baseline_nodes",
        ],
    )
    return {row["task_id"]: row for row in rows}


def _block_gaps(block_scores_path: Path | None) -> dict[str, float]:
    if not block_scores_path or not block_scores_path.exists():
        return {}
    gaps: dict[str, float] = {}
    for row in _read_csv(block_scores_path):
        block = str(row.get("block", "")).replace("block", "").zfill(2)
        gap = _as_float(row.get("estimated_gap_vs_andrey"), 0.0)
        # Negative gap means we lag Andrey in that block. Convert to positive urgency.
        gaps[block] = max(0.0, -gap)
    return gaps


def build_priority_queue(
    data_dir: Path,
    priority_report: Path,
    baseline_by_task: dict[str, dict],
    block_scores_path: Path | None,
    limit: int,
) -> list[TaskPriority]:
    coverage = {row["task_id"]: row for row in _read_csv(priority_report) if row.get("task_id")}
    block_gaps = _block_gaps(block_scores_path)
    queue: list[TaskPriority] = []
    for task_path in sorted(data_dir.glob("task*.json")):
        task_id = task_path.stem
        block = _block_id(task_id)
        base = baseline_by_task.get(task_id, {})
        cov = coverage.get(task_id, {})
        cost = _as_float(base.get("baseline_cost") or cov.get("baseline_cost"), 0.0)
        score = _as_float(base.get("baseline_score") or cov.get("baseline_estimated_score"), 0.0)
        ops = str(base.get("baseline_ops") or cov.get("ops") or "")
        valid = _as_bool(base.get("baseline_valid") or cov.get("baseline_validates_train_test_arcgen"))
        priority = 0.0
        reasons: list[str] = []
        if block in WEAK_BLOCKS:
            priority += 50.0
            reasons.append(f"weak_block:{block}")
        if block in block_gaps:
            priority += block_gaps[block] * 2.0
            reasons.append(f"block_gap:{block_gaps[block]:.2f}")
        if not valid:
            priority += 35.0
            reasons.append("baseline_invalid_local")
        if cost:
            priority += min(50.0, math.log(max(cost, 1)) * 3.0)
        if score and score < 13.5:
            priority += (13.5 - score) * 10.0
            reasons.append(f"low_score:{score:.2f}")
        if any(op in ops.split("+") for op in ("Conv", "Gemm", "MatMul", "QLinearMatMul", "ConvTranspose")):
            priority += 15.0
            reasons.append("matrix_or_conv_ops")
        if _as_bool(cov.get("diagnostic_python_solution_exists")):
            priority += 20.0
            reasons.append("diagnostic_candidate")
        if _as_bool(cov.get("generated_onnx_candidate_exists")):
            priority += 8.0
            reasons.append("generated_candidate_seen")
        priority += max(0.0, _as_float(cov.get("priority_score"), 0.0)) / 10.0
        queue.append(TaskPriority(task_id=task_id, priority=priority, reasons=";".join(reasons)))
    queue.sort(key=lambda item: (-item.priority, _task_num(item.task_id)))
    if limit:
        return queue[:limit]
    return queue


def _validate_exact(model_path: Path, task_path: Path) -> tuple[bool, str]:
    stats = score_path(model_path, task_path)
    if stats.valid is True:
        return True, "ok"
    return False, stats.reason


def _hunt_one_task(payload: dict) -> dict:
    task_id = payload["task_id"]
    task_path = Path(payload["task_path"])
    task = load_task(task_path)
    baseline = payload["baseline"]
    baseline_cost = int(float(baseline["baseline_cost"]))
    baseline_score = float(baseline["baseline_score"])
    families = payload["families"]
    max_candidates = int(payload["max_candidates"])
    out_dir = Path(payload["out_dir"])
    priority = float(payload["priority"])
    started = time.monotonic()
    counts: Counter = Counter()
    candidates: list[dict] = []
    rejected: list[dict] = []
    replacements: list[dict] = []
    task_models_dir = out_dir / "models" / task_id
    task_models_dir.mkdir(parents=True, exist_ok=True)
    best_replacement: dict | None = None
    best_score_delta = 0.0

    for family, candidate in _candidate_stream(task, max_candidates, families, counts):
        elapsed = time.monotonic() - started
        if elapsed > float(payload["task_timeout"]):
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": "",
                    "stage": "timeout",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": "",
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": "",
                    "reason": f"task timeout after {payload['task_timeout']}s",
                    "elapsed_seconds": f"{elapsed:.3f}",
                }
            )
            break
        if candidate is None:
            continue
        counts[f"train_hits:{family}"] += 1
        if candidate.export_kind not in EXPORTABLE_KINDS:
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": candidate.name,
                    "stage": "diagnostic_only",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": "",
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": "",
                    "reason": f"no safe exporter for export_kind={candidate.export_kind}",
                    "elapsed_seconds": f"{elapsed:.3f}",
                }
            )
            continue
        candidate_path = task_models_dir / f"{candidate.name}_{len(candidates):04d}.onnx"
        ok, size, reason = _safe_export_and_validate(task, candidate, candidate_path)
        if not ok:
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": candidate.name,
                    "stage": "export_or_runtime",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": "",
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": "",
                    "reason": reason,
                    "elapsed_seconds": f"{time.monotonic() - started:.3f}",
                }
            )
            continue
        strict = validate_model(candidate_path, task_path, max_opset=20, max_ir=10)
        if not strict.ok:
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": candidate.name,
                    "stage": "strict_validate",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": "",
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": "",
                    "reason": ";".join(strict.reasons[:8]),
                    "elapsed_seconds": f"{time.monotonic() - started:.3f}",
                }
            )
            candidate_path.unlink(missing_ok=True)
            continue
        exact_ok, exact_reason = _validate_exact(candidate_path, task_path)
        if not exact_ok:
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": candidate.name,
                    "stage": "exact_validate",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": "",
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": "",
                    "reason": exact_reason,
                    "elapsed_seconds": f"{time.monotonic() - started:.3f}",
                }
            )
            candidate_path.unlink(missing_ok=True)
            continue
        cand_stats = score_path(candidate_path, task_path)
        score_delta = cand_stats.estimated_score - baseline_score
        candidate_row = {
            "task_id": task_id,
            "priority": f"{priority:.3f}",
            "family": family,
            "rule": candidate.name,
            "params": json.dumps(candidate.params, sort_keys=True),
            "onnx_path": str(candidate_path),
            "candidate_cost": cand_stats.cost,
            "candidate_score": f"{cand_stats.estimated_score:.6f}",
            "candidate_size": size,
            "baseline_cost": baseline_cost,
            "baseline_score": f"{baseline_score:.6f}",
            "score_delta": f"{score_delta:.6f}",
            "strict_ok": "true",
            "reason": reason,
            "elapsed_seconds": f"{time.monotonic() - started:.3f}",
        }
        candidates.append(candidate_row)
        materially_better = cand_stats.cost < baseline_cost or score_delta >= float(payload["material_score_delta"])
        if materially_better:
            repl_row = {
                "task_id": task_id,
                "priority": f"{priority:.3f}",
                "family": family,
                "rule": candidate.name,
                "onnx_path": str(candidate_path),
                "baseline_cost": baseline_cost,
                "candidate_cost": cand_stats.cost,
                "baseline_score": f"{baseline_score:.6f}",
                "candidate_score": f"{cand_stats.estimated_score:.6f}",
                "score_delta": f"{score_delta:.6f}",
                "reason": reason,
            }
            if best_replacement is None or score_delta > best_score_delta:
                best_replacement = repl_row
                best_score_delta = score_delta
        else:
            rejected.append(
                {
                    "task_id": task_id,
                    "priority": f"{priority:.3f}",
                    "family": family,
                    "rule": candidate.name,
                    "stage": "not_better_than_baseline",
                    "baseline_cost": baseline_cost,
                    "candidate_cost": cand_stats.cost,
                    "baseline_score": f"{baseline_score:.6f}",
                    "candidate_score": f"{cand_stats.estimated_score:.6f}",
                    "reason": f"score_delta={score_delta:.6f}",
                    "elapsed_seconds": f"{time.monotonic() - started:.3f}",
                }
            )
            candidate_path.unlink(missing_ok=True)
    if best_replacement is not None:
        keep_path = out_dir / "models" / f"{task_id}.onnx"
        shutil.copy2(best_replacement["onnx_path"], keep_path)
        best_replacement["onnx_path"] = str(keep_path)
        replacements.append(best_replacement)
    return {
        "task_id": task_id,
        "elapsed": time.monotonic() - started,
        "counts": dict(counts),
        "candidates": candidates,
        "replacements": replacements,
        "rejected": rejected,
    }


def _write_progress(path: Path, completed: int, total: int, queue: list[TaskPriority], replacements: list[dict], counts: Counter) -> None:
    lines = [
        "# Local Hunter Progress",
        "",
        f"- completed: {completed}/{total}",
        f"- replacements: {len(replacements)}",
        f"- candidates tested: {counts['candidates_total']}",
        f"- train hits: {sum(v for k, v in counts.items() if k.startswith('train_hits:'))}",
        "",
        "## Current Replacements",
    ]
    if replacements:
        for row in sorted(replacements, key=lambda r: float(r.get("score_delta", 0)), reverse=True):
            lines.append(
                f"- {row['task_id']}: {row['rule']} ({row['family']}), "
                f"delta={row['score_delta']}, cost {row['baseline_cost']} -> {row['candidate_cost']}"
            )
    else:
        lines.append("- none yet")
    lines += ["", "## Top Queue"]
    for item in queue[:30]:
        lines.append(f"- {item.task_id}: priority={item.priority:.2f} {item.reasons}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def _build_candidate_zip(baseline_zip: Path, replacements: list[dict], out_zip: Path) -> int:
    if not replacements:
        return 0
    by_task = {row["task_id"]: Path(row["onnx_path"]) for row in replacements}
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(baseline_zip) as zin, zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        count = 0
        for i in range(1, 401):
            name = f"task{i:03d}.onnx"
            task_id = Path(name).stem
            if task_id in by_task:
                zout.write(by_task[task_id], name)
            else:
                zout.writestr(name, zin.read(name))
            count += 1
    return count


def run(args: argparse.Namespace) -> None:
    baseline_zip = Path(args.baseline)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not baseline_zip.exists():
        raise FileNotFoundError(baseline_zip)
    baseline_extract_dir = out_dir / "baseline_models"
    baseline_files = _extract_baseline(baseline_zip, baseline_extract_dir)
    baseline_by_task = _baseline_stats(baseline_extract_dir, data_dir, out_dir / "baseline_costs.csv")
    block_scores = Path(args.block_scores) if args.block_scores else Path("submissions/block_ablation/block_scores.csv")
    queue = build_priority_queue(data_dir, Path(args.priority_report), baseline_by_task, block_scores, args.task_limit)
    families = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else DEFAULT_FAMILIES
    unknown = [f for f in families if f not in ALL_FAMILIES]
    if unknown:
        raise ValueError(f"Unknown families: {unknown}")

    candidates_path = out_dir / "candidates.csv"
    replacements_path = out_dir / "replacements.csv"
    rejected_path = out_dir / "rejected.csv"
    progress_path = out_dir / "progress.md"
    candidates = _read_csv(candidates_path) if args.resume else []
    replacements = _read_csv(replacements_path) if args.resume else []
    rejected = _read_csv(rejected_path) if args.resume else []
    done = {row["task_id"] for row in candidates + rejected + replacements if row.get("task_id")} if args.resume else set()
    counts: Counter = Counter()
    start = time.monotonic()
    deadline = start + args.time_limit_minutes * 60
    remaining = [item for item in queue if item.task_id not in done]
    total = len(queue)
    completed = total - len(remaining)
    _write_progress(progress_path, completed, total, queue, replacements, counts)

    def payload_for(item: TaskPriority) -> dict:
        return {
            "task_id": item.task_id,
            "task_path": str(data_dir / f"{item.task_id}.json"),
            "baseline_path": str(baseline_files[item.task_id]),
            "baseline": baseline_by_task[item.task_id],
            "families": families,
            "max_candidates": args.max_candidates_per_task,
            "task_timeout": args.task_timeout_seconds,
            "out_dir": str(out_dir),
            "priority": item.priority,
            "material_score_delta": args.material_score_delta,
        }

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        in_flight = {}
        iterator = iter(remaining)
        while time.monotonic() < deadline:
            while len(in_flight) < max(1, args.workers):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                in_flight[pool.submit(_hunt_one_task, payload_for(item))] = item
            if not in_flight:
                break
            timeout = max(1.0, min(10.0, deadline - time.monotonic()))
            done_futures, _pending = wait(list(in_flight), timeout=timeout, return_when=FIRST_COMPLETED)
            if not done_futures:
                continue
            for fut in done_futures:
                item = in_flight.pop(fut)
                try:
                    result = fut.result()
                except Exception as exc:
                    rejected.append(
                        {
                            "task_id": item.task_id,
                            "priority": f"{item.priority:.3f}",
                            "family": "",
                            "rule": "",
                            "stage": "worker_error",
                            "baseline_cost": baseline_by_task.get(item.task_id, {}).get("baseline_cost", ""),
                            "candidate_cost": "",
                            "baseline_score": baseline_by_task.get(item.task_id, {}).get("baseline_score", ""),
                            "candidate_score": "",
                            "reason": f"{type(exc).__name__}: {exc}",
                            "elapsed_seconds": "",
                        }
                    )
                else:
                    counts.update(result.get("counts", {}))
                    candidates.extend(result.get("candidates", []))
                    rejected.extend(result.get("rejected", []))
                    for row in result.get("replacements", []):
                        replacements = [r for r in replacements if r.get("task_id") != row.get("task_id")]
                        replacements.append(row)
                completed += 1
                _atomic_write_rows(candidates_path, candidates, CANDIDATE_FIELDS)
                _atomic_write_rows(replacements_path, replacements, REPLACEMENT_FIELDS)
                _atomic_write_rows(rejected_path, rejected, REJECTED_FIELDS)
                _write_progress(progress_path, completed, total, queue, replacements, counts)
                break
        for fut in in_flight:
            fut.cancel()

    if replacements:
        count = _build_candidate_zip(baseline_zip, replacements, out_dir / "candidate_submission.zip")
        print(f"candidate submission: {out_dir / 'candidate_submission.zip'} ({count} ONNX)")
    else:
        print("candidate submission: none (no replacement beats baseline)")
    print(f"progress: {progress_path}")
    print(f"candidates: {candidates_path}")
    print(f"replacements: {replacements_path}")
    print(f"rejected: {rejected_path}")
    print(f"completed: {completed}/{total}")
    print(f"replacements found: {len(replacements)}")
    if replacements:
        for row in sorted(replacements, key=lambda r: float(r.get("score_delta", 0)), reverse=True)[:20]:
            print(
                f"{row['task_id']}: {row['rule']} {row['baseline_cost']}->{row['candidate_cost']} "
                f"delta={row['score_delta']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="submissions/best_5743_35_submission.zip")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--priority-report", default="submissions/rule_coverage_report.csv")
    ap.add_argument("--block-scores", default="submissions/block_ablation/block_scores.csv")
    ap.add_argument("--out-dir", default="submissions/local_hunter_8h")
    ap.add_argument("--time-limit-minutes", type=float, default=480)
    ap.add_argument("--task-timeout-seconds", type=float, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-candidates-per-task", type=int, default=50000)
    ap.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    ap.add_argument("--material-score-delta", type=float, default=0.05)
    ap.add_argument("--task-limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
