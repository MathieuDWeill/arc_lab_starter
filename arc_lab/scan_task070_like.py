from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from arc_lab.local_cost_oracle import cost_model
except Exception:  # pragma: no cover - keeps this diagnostic usable in thin envs
    cost_model = None


SCOPES = ("full", "inside", "border")
MODES = ("target_only", "background_only", "overwrite")
WEAK_BLOCK_GAPS = {
    "00": -26.24,
    "01": -13.27,
    "02": -14.59,
    "03": -17.24,
    "04": -8.74,
    "05": -0.42,
    "06": 0.15,
    "07": 1.82,
    "08": -10.94,
    "09": -10.85,
}
WEAK_BLOCKS = {block for block, gap in WEAK_BLOCK_GAPS.items() if gap < -10.0}


def task_num(task_id: str) -> int:
    return int(task_id.replace("task", ""))


def block_id(task_id: str) -> str:
    return f"{(task_num(task_id) - 1) // 40:02d}"


def load_pairs(path: Path) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    task = json.loads(path.read_text())
    pairs: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for split in ("train", "test", "arc-gen"):
        for idx, pair in enumerate(task.get(split, []) or []):
            if "input" in pair and "output" in pair:
                pairs.append(
                    (
                        split,
                        idx,
                        np.array(pair["input"], dtype=np.int16),
                        np.array(pair["output"], dtype=np.int16),
                    )
                )
    return pairs


def apply_rule(
    grid: np.ndarray,
    bbox_color: int,
    target_color: int,
    fill_color: int,
    scope: str,
    mode: str,
) -> np.ndarray | None:
    positions = np.argwhere(grid == bbox_color)
    if len(positions) == 0:
        return None
    r0, c0 = positions.min(axis=0)
    r1, c1 = positions.max(axis=0)
    mask = np.zeros(grid.shape, dtype=bool)
    if scope == "full":
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
    elif scope == "inside":
        if r1 - r0 >= 2 and c1 - c0 >= 2:
            mask[r0 + 1 : r1, c0 + 1 : c1] = True
    elif scope == "border":
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
        if r1 - r0 >= 2 and c1 - c0 >= 2:
            mask[r0 + 1 : r1, c0 + 1 : c1] = False
    else:
        raise ValueError(f"unknown scope {scope}")

    out = grid.copy()
    if mode == "target_only":
        out[mask & (grid == target_color)] = fill_color
    elif mode == "background_only":
        out[mask & (grid == 0)] = fill_color
    elif mode == "overwrite":
        out[mask] = fill_color
    else:
        raise ValueError(f"unknown mode {mode}")
    return out


def transitions_for_pairs(pairs: Iterable[tuple[str, int, np.ndarray, np.ndarray]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for _, _, inp, out in pairs:
        if inp.shape != out.shape:
            counts["shape_change"] += 1
            continue
        diff = inp != out
        for src, dst in zip(inp[diff].tolist(), out[diff].tolist()):
            counts[f"{int(src)}->{int(dst)}"] += 1
    return counts


def search_task(task_id: str, pairs: list[tuple[str, int, np.ndarray, np.ndarray]]) -> tuple[list[dict], dict]:
    reject = {
        "task_id": task_id,
        "pairs": len(pairs),
        "same_shape": "true",
        "single_transition": "",
        "best_pairs_passed": 0,
        "best_pixel_accuracy": "0.000000",
        "best_rule": "",
        "reason": "",
    }
    if not pairs:
        reject["same_shape"] = "false"
        reject["reason"] = "no_exact_output_pairs"
        return [], reject
    if any(inp.shape != out.shape for _, _, inp, out in pairs):
        reject["same_shape"] = "false"
        reject["reason"] = "shape_change_excluded"
        return [], reject

    transitions = transitions_for_pairs(pairs)
    transition_keys = [k for k in transitions if k != "shape_change"]
    if len(transition_keys) == 1:
        reject["single_transition"] = transition_keys[0]
    else:
        reject["single_transition"] = "+".join(sorted(transition_keys))[:200]

    # Exact task070-like rules can only create the transitions observed in the
    # task. Use that to keep the scan deterministic but fast.
    transition_pairs: set[tuple[int, int]] = set()
    for key in transition_keys:
        try:
            src_s, dst_s = key.split("->", 1)
            transition_pairs.add((int(src_s), int(dst_s)))
        except Exception:
            pass
    candidate_specs: set[tuple[int, int, str]] = set()
    for src, dst in transition_pairs:
        candidate_specs.add((src, dst, "target_only"))
        if src == 0:
            candidate_specs.add((0, dst, "background_only"))
        candidate_specs.add((src, dst, "overwrite"))
    # Overwrite mode ignores target_color, but keeping one observed source in
    # the row makes the reports easier to read.
    for dst in {dst for _, dst in transition_pairs}:
        candidate_specs.add((next(iter(transition_pairs))[0] if transition_pairs else 0, dst, "overwrite"))
    if not candidate_specs:
        reject["reason"] = "no_changed_pixels"
        return [], reject

    exact_hits: list[dict] = []
    best: tuple[float, int, str, str] = (-1.0, 0, "", "")

    for bbox_color in range(10):
        for target_color, fill_color, mode in sorted(candidate_specs):
            for scope in SCOPES:
                pairs_passed = 0
                first_fail = ""
                changed_total = 0
                for split, idx, inp, out in pairs:
                    pred = apply_rule(inp, bbox_color, target_color, fill_color, scope, mode)
                    if pred is None:
                        if not first_fail:
                            first_fail = f"{split}:{idx}:missing_bbox_color"
                        break
                    changed_total += int((pred != inp).sum())
                    if np.array_equal(pred, out):
                        pairs_passed += 1
                    else:
                        bad = np.argwhere(pred != out)
                        if len(bad):
                            r, c = bad[0]
                            first_fail = (
                                f"{split}:{idx}:first_mismatch@{int(r)},{int(c)}"
                                f":pred={int(pred[r, c])}:out={int(out[r, c])}:in={int(inp[r, c])}"
                            )
                        break
                prefix_accuracy = pairs_passed / max(1, len(pairs))
                rule = f"bbox={bbox_color}|target={target_color}|fill={fill_color}|scope={scope}|mode={mode}"
                if (pairs_passed, prefix_accuracy) > (best[1], best[0]):
                    best = (prefix_accuracy, pairs_passed, rule, first_fail)
                if pairs_passed == len(pairs):
                    exact_hits.append(
                        {
                            "task_id": task_id,
                            "bbox_source_color": bbox_color,
                            "target_color": target_color,
                            "fill_color": fill_color,
                            "bbox_mode": scope,
                            "recolor_mode": mode,
                            "preservation_rule": (
                                "preserve all other pixels"
                                if mode in {"target_only", "background_only"}
                                else "overwrite bbox pixels"
                            ),
                            "pairs_validated": len(pairs),
                            "single_transition": reject["single_transition"],
                            "avg_changed_pixels_by_rule": f"{changed_total / max(1, len(pairs)):.2f}",
                            "expected_onnx_ops": (
                                "Slice+ReduceSum+Greater+fixed_triangular_MatMul+"
                                "And/Or/Not+channelwise_Concat"
                            ),
                            "estimated_exporter_difficulty": "medium",
                            "similarity_to_task070": similarity_score(
                                bbox_color, target_color, fill_color, scope, mode, reject["single_transition"]
                            ),
                        }
                    )

    reject["best_pairs_passed"] = best[1]
    reject["best_pixel_accuracy"] = f"{best[0]:.6f}"
    reject["best_rule"] = best[2]
    reject["reason"] = "no_exact_task070_like_rule" if not exact_hits else "exact_hit_found"
    return exact_hits, reject


def similarity_score(
    bbox_color: int,
    target_color: int,
    fill_color: int,
    scope: str,
    mode: str,
    transition: str,
) -> str:
    score = 0.0
    if scope == "full":
        score += 0.20
    if mode == "target_only":
        score += 0.25
    if transition == f"{target_color}->{fill_color}":
        score += 0.25
    if bbox_color not in {target_color, fill_color}:
        score += 0.20
    if target_color != fill_color:
        score += 0.10
    return f"{score:.2f}"


def read_baseline_reports() -> dict[str, dict]:
    result: dict[str, dict] = {}
    for filename in ("submissions/rule_coverage_report.csv", "submissions/local_hunter_8h/baseline_costs.csv"):
        path = Path(filename)
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                task_id = row.get("task_id", "")
                if task_id:
                    result.setdefault(task_id, {}).update(row)
    return result


def extract_and_score_baseline(baseline_zip: Path, task_id: str, data_dir: Path) -> tuple[int, float, str]:
    if cost_model is None or not baseline_zip.exists():
        return 0, 0.0, "unavailable"
    member = f"{task_id}.onnx"
    try:
        with zipfile.ZipFile(baseline_zip) as z:
            if member not in z.namelist():
                return 0, 0.0, "missing"
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / member
                out.write_bytes(z.read(member))
                stats = cost_model(out, run_profile=False)
                return int(stats.cost), float(stats.estimated_score), stats.reason or "ok"
    except Exception as exc:
        return 0, 0.0, f"error:{type(exc).__name__}:{exc}"


def enrich_hits(hits: list[dict], baseline_reports: dict[str, dict], baseline_zip: Path, data_dir: Path) -> None:
    for row in hits:
        task_id = row["task_id"]
        block = block_id(task_id)
        row["block_id"] = block
        row["weak_block"] = str(block in WEAK_BLOCKS).lower()
        row["weak_block_gap_vs_andrey"] = f"{WEAK_BLOCK_GAPS.get(block, 0.0):.2f}"

        report = baseline_reports.get(task_id, {})
        cost = report.get("baseline_cost") or report.get("baseline_cost", "")
        score = report.get("baseline_estimated_score") or report.get("baseline_score") or ""
        reason = report.get("baseline_validation_reason") or report.get("baseline_reason") or ""
        if not cost or not score:
            c, s, fallback_reason = extract_and_score_baseline(baseline_zip, task_id, data_dir)
            cost, score = str(c), f"{s:.6f}" if s else ""
            reason = reason or fallback_reason
        row["baseline_cost"] = cost
        row["baseline_score"] = score
        row["baseline_validation_reason"] = reason
        try:
            c_int = int(float(cost))
            row["expected_local_gain_if_45k_exporter"] = f"{math.log(c_int) - math.log(45000):.3f}"
        except Exception:
            row["expected_local_gain_if_45k_exporter"] = ""


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_summary(out_dir: Path, hits: list[dict], rejected: list[dict]) -> None:
    known_done = {"task070"}
    known_rejected = {"task166"}
    sorted_hits = sorted(hits, key=lambda r: int(float(r.get("baseline_cost") or 0)), reverse=True)
    weak_hits = [r for r in sorted_hits if r.get("weak_block") == "true"]
    top_exporters = [
        r
        for r in sorted_hits
        if r["task_id"] not in known_done
        and r["task_id"] not in known_rejected
        if int(float(r.get("baseline_cost") or 0)) > 50000
        and r.get("recolor_mode") == "target_only"
        and r.get("bbox_mode") in {"full", "inside", "border"}
    ][:3]

    lines: list[str] = []
    lines.append("# task070-like Bbox/Mask Recolor Scan\n")
    lines.append("Confirmation-only scanner. No ONNX was generated, no solver code was changed, no zip was touched, and no Kaggle command was run.\n")
    lines.append("## Scan Definition\n")
    lines.append("- Specific bbox source color `C=0..9` only.")
    lines.append("- Target color `A=0..9`, fill color `B=0..9`.")
    lines.append("- Bbox mode: `full`, `inside`, `border`.")
    lines.append("- Recolor mode: `target_only`, `background_only`, `overwrite`.")
    lines.append("- Explicitly excluded: all-nonzero bbox, connected components, flood fill, dynamic crop, non-rectangular masks.\n")
    lines.append("## Results\n")
    lines.append(f"- Exact hits: `{len(hits)}`")
    lines.append(f"- Rejected/no exact simple rule: `{sum(1 for r in rejected if r.get('reason') == 'no_exact_task070_like_rule')}`")
    lines.append(f"- Tasks skipped: `{sum(1 for r in rejected if r.get('reason') != 'no_exact_task070_like_rule' and r.get('reason') != 'exact_hit_found')}`\n")

    def add_table(title: str, rows: list[dict]) -> None:
        lines.append(f"## {title}\n")
        if not rows:
            lines.append("No rows.\n")
            return
        lines.append("| task | rule | baseline cost | score | weak block | similarity | expected gain |")
        lines.append("|---|---|---:|---:|---|---:|---:|")
        for r in rows[:10]:
            rule = (
                f"bbox {r['bbox_source_color']}; {r['target_color']}->{r['fill_color']}; "
                f"{r['bbox_mode']}; {r['recolor_mode']}"
            )
            lines.append(
                f"| `{r['task_id']}` | {rule} | {r.get('baseline_cost','')} | "
                f"{r.get('baseline_score','')} | {r.get('block_id','')}:{r.get('weak_block','')} | "
                f"{r.get('similarity_to_task070','')} | {r.get('expected_local_gain_if_45k_exporter','')} |"
            )
        lines.append("")

    add_table("Top 10 Hits by Baseline Cost", sorted_hits)
    add_table("Top 10 Hits in Weak Blocks", weak_hits)
    lines.append("## Recommended First 3 Exporters\n")
    if not top_exporters:
        lines.append(
            "No new high-ROI exporter candidates found. The exact hits are either already promoted "
            "(`task070`), already Kaggle-rejected (`task166`), or near-floor (`task171`, `task276`, `task309`). "
            "Continue with a different primitive family rather than task070-like bbox masks.\n"
        )
    else:
        for i, r in enumerate(top_exporters, 1):
            lines.append(
                f"{i}. `{r['task_id']}`: bbox color `{r['bbox_source_color']}`, "
                f"`{r['target_color']} -> {r['fill_color']}`, mode `{r['bbox_mode']}`, "
                f"recolor `{r['recolor_mode']}`, cost `{r.get('baseline_cost','')}`."
            )
        lines.append(
            "\nCaution: none of these are as strong as `task070` unless baseline cost is high "
            "and the task has not already been Kaggle-probed."
        )
        lines.append("")
    lines.append("## Codex Prompt Template\n")
    lines.append("```text")
    lines.append("Implement exactly one task-specific exporter for TASK_ID from the task070-like scan.")
    lines.append("Protected best: submissions/best_5744_16_submission.zip.")
    lines.append("Rule from exact_hits.csv: bbox source color C, target color A, fill color B, bbox mode MODE, recolor mode target_only/background_only/overwrite.")
    lines.append("First re-confirm the Python rule on train + test + arc-gen. If it no longer matches exactly, stop and reject.")
    lines.append("Only if exact, implement a tiny static ONNX using Slice, ReduceSum, fixed triangular MatMul, bool And/Or/Not, and channel-wise Concat.")
    lines.append("Validate exact, run strict Kaggle validator, compare NeuroGolf cost to protected best, and build only an isolated probe zip if candidate beats protected best.")
    lines.append("Do not touch pipeline_search, do not overwrite submission.zip, do not submit to Kaggle, and do not generalize beyond the selected task.")
    lines.append("```")
    lines.append("")

    (out_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan all ARC tasks for exact task070-like bbox/mask recolor rules.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--baseline", default="submissions/best_5744_16_submission.zip")
    parser.add_argument("--out-dir", default="submissions/task070_like_scan")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    baseline_zip = Path(args.baseline)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_reports = read_baseline_reports()
    all_hits: list[dict] = []
    rejected: list[dict] = []
    for num in range(1, 401):
        task_id = f"task{num:03d}"
        path = data_dir / f"{task_id}.json"
        if not path.exists():
            rejected.append(
                {
                    "task_id": task_id,
                    "pairs": 0,
                    "same_shape": "false",
                    "single_transition": "",
                    "best_pairs_passed": 0,
                    "best_pixel_accuracy": "0.000000",
                    "best_rule": "",
                    "reason": "missing_task_json",
                }
            )
            continue
        pairs = load_pairs(path)
        hits, reject = search_task(task_id, pairs)
        all_hits.extend(hits)
        rejected.append(reject)

    enrich_hits(all_hits, baseline_reports, baseline_zip, data_dir)
    hit_fields = [
        "task_id",
        "bbox_source_color",
        "target_color",
        "fill_color",
        "bbox_mode",
        "recolor_mode",
        "preservation_rule",
        "pairs_validated",
        "single_transition",
        "avg_changed_pixels_by_rule",
        "baseline_cost",
        "baseline_score",
        "baseline_validation_reason",
        "block_id",
        "weak_block",
        "weak_block_gap_vs_andrey",
        "similarity_to_task070",
        "expected_local_gain_if_45k_exporter",
        "expected_onnx_ops",
        "estimated_exporter_difficulty",
    ]
    reject_fields = [
        "task_id",
        "pairs",
        "same_shape",
        "single_transition",
        "best_pairs_passed",
        "best_pixel_accuracy",
        "best_rule",
        "reason",
    ]
    write_csv(out_dir / "exact_hits.csv", all_hits, hit_fields)
    write_csv(out_dir / "rejected_summary.csv", rejected, reject_fields)
    make_summary(out_dir, all_hits, rejected)

    print(f"exact_hits={len(all_hits)}")
    print(f"wrote {out_dir / 'exact_hits.csv'}")
    print(f"wrote {out_dir / 'rejected_summary.csv'}")
    print(f"wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
