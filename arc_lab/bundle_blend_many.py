from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from arc_lab.bundle_import import _bundle_label, import_many
from arc_lab.local_cost_oracle import CostStats, score_path
from arc_lab.onnx_fusions import fuse_directory


@dataclass
class Candidate:
    task_id: str
    source: str
    path: Path
    phase: str
    stats: CostStats
    sha256: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_map(directory: Path, source: str, phase: str) -> list[tuple[str, str, Path]]:
    return [(p.stem, source, p) for p in sorted(directory.glob('task*.onnx'))]


def _score_candidate(path: Path, task_id: str, source: str, phase: str, data_dir: Path, cache: dict[tuple[str, str], CostStats]) -> Candidate:
    digest = _sha256(path)
    key = (digest, task_id)
    if key not in cache:
        task_path = data_dir / f'{task_id}.json'
        cache[key] = score_path(path, task_path if task_path.exists() else None)
    return Candidate(task_id, source, path, phase, cache[key], digest)


def _pick_best(candidates: list[Candidate]) -> Candidate | None:
    valid = [c for c in candidates if c.stats.valid is True]
    if valid:
        return max(valid, key=lambda c: (c.stats.estimated_score, -c.stats.cost, -c.stats.size_bytes, c.source))
    readable = [c for c in candidates if c.stats.readable and not c.stats.banned_ops]
    if readable:
        return max(readable, key=lambda c: (c.stats.estimated_score, -c.stats.cost, -c.stats.size_bytes, c.source))
    return candidates[0] if candidates else None


def _write_zip(files: dict[str, Path], out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, arcname=name)


def _write_candidate_reports(
    candidates_by_task: dict[str, list[Candidate]],
    chosen: dict[str, Candidate],
    report_path: Path,
    best_source_path: Path,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for task_id, candidates in sorted(candidates_by_task.items()):
        best = chosen.get(task_id)
        best_score = best.stats.estimated_score if best else 0.0
        for cand in candidates:
            rejected = ''
            if best is not cand:
                if cand.stats.valid is not True:
                    rejected = cand.stats.reason or 'not_validated'
                elif best and cand.stats.estimated_score < best.stats.estimated_score:
                    rejected = 'lower_score'
                elif best and cand.stats.estimated_score == best.stats.estimated_score:
                    rejected = 'tie_lost'
            rows.append({
                'task_id': task_id,
                'source': cand.source,
                'phase': cand.phase,
                'chosen': str(best is cand).lower(),
                'valid': '' if cand.stats.valid is None else str(cand.stats.valid).lower(),
                'estimated_score': f'{cand.stats.estimated_score:.6f}',
                'best_score': f'{best_score:.6f}',
                'estimated_gain_vs_chosen': f'{cand.stats.estimated_score - best_score:.6f}',
                'params': cand.stats.params,
                'memory': cand.stats.memory,
                'cost': cand.stats.cost,
                'size_bytes': cand.stats.size_bytes,
                'nodes': cand.stats.nodes,
                'ops': cand.stats.ops,
                'sha256': cand.sha256,
                'path': str(cand.path),
                'rejected_reason': rejected,
                'reason': cand.stats.reason,
            })
    with report_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    best_rows = []
    for task_id, cand in sorted(chosen.items()):
        best_rows.append({
            'task_id': task_id,
            'source': cand.source,
            'phase': cand.phase,
            'valid': '' if cand.stats.valid is None else str(cand.stats.valid).lower(),
            'estimated_score': f'{cand.stats.estimated_score:.6f}',
            'params': cand.stats.params,
            'memory': cand.stats.memory,
            'cost': cand.stats.cost,
            'size_bytes': cand.stats.size_bytes,
            'sha256': cand.sha256,
            'path': str(cand.path),
            'reason': cand.stats.reason,
        })
    with best_source_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(best_rows[0].keys()) if best_rows else [])
        writer.writeheader()
        writer.writerows(best_rows)


def _score_bundle_dir(directory: Path, data_dir: Path, label: str, cache: dict[tuple[str, str], CostStats]) -> tuple[float, int]:
    total = 0.0
    count = 0
    for path in sorted(directory.glob('task*.onnx')):
        cand = _score_candidate(path, path.stem, label, 'baseline', data_dir, cache)
        if cand.stats.valid is True:
            total += cand.stats.estimated_score
            count += 1
    return total, count


def blend_many(
    bases: list[str | Path],
    ours: str | Path | None,
    data_dir: str | Path,
    out_zip: str | Path,
    work_dir: str | Path,
    report_path: str | Path,
    fusion_report_path: str | Path,
    best_source_path: str | Path,
    catalog_path: str | Path,
) -> dict:
    data_dir = Path(data_dir)
    out_zip = Path(out_zip)
    work_dir = Path(work_dir)
    report_path = Path(report_path)
    fusion_report_path = Path(fusion_report_path)
    best_source_path = Path(best_source_path)
    catalog_path = Path(catalog_path)
    imported_root = work_dir / 'imported'
    public_zip = work_dir / 'public_best.zip'
    fused_dir = work_dir / 'public_fused'
    fused_zip = work_dir / 'public_fused.zip'
    final_dir = work_dir / 'final_files'
    final_dir.mkdir(parents=True, exist_ok=True)

    catalog = import_many(bases, imported_root, catalog_path)
    score_cache: dict[tuple[str, str], CostStats] = {}
    baseline_scores: dict[str, dict] = {}
    candidates_by_task: dict[str, list[Candidate]] = defaultdict(list)

    for bundle in catalog['bundles']:
        label = str(bundle['label'])
        directory = Path(str(bundle['out_dir']))
        score, count = _score_bundle_dir(directory, data_dir, label, score_cache)
        baseline_scores[label] = {'score': score, 'validated': count, 'path': bundle['path']}
        for task_id, source, path in _model_map(directory, label, 'public_base'):
            candidates_by_task[task_id].append(_score_candidate(path, task_id, source, 'public_base', data_dir, score_cache))

    public_chosen = {task_id: _pick_best(cands) for task_id, cands in candidates_by_task.items()}
    public_files = {f'{task_id}.onnx': cand.path for task_id, cand in public_chosen.items() if cand is not None}
    _write_zip(public_files, public_zip)
    public_score = sum(c.stats.estimated_score for c in public_chosen.values() if c and c.stats.valid is True)

    fusion = fuse_directory(public_zip, data_dir, fused_dir, fused_zip, fusion_report_path)
    fused_candidates: dict[str, Candidate] = {}
    for task_id, source, path in _model_map(fused_dir, 'public_fused', 'fusion'):
        cand = _score_candidate(path, task_id, source, 'fusion', data_dir, score_cache)
        fused_candidates[task_id] = cand

    final_candidates_by_task: dict[str, list[Candidate]] = defaultdict(list)
    report_candidates_by_task: dict[str, list[Candidate]] = defaultdict(list)
    for task_id, cands in candidates_by_task.items():
        report_candidates_by_task[task_id].extend(cands)
    for task_id, cand in fused_candidates.items():
        final_candidates_by_task[task_id].append(cand)
        report_candidates_by_task[task_id].append(cand)
    if ours is not None:
        ours_path = Path(ours)
        ours_dirs = [ours_path]
        if ours_path.is_file():
            with tempfile.TemporaryDirectory() as td:
                raise ValueError('Use a directory for --ours; zip input for ours is intentionally not supported in this workflow')
        for directory in ours_dirs:
            for task_id, source, path in _model_map(directory, 'ours', 'ours'):
                cand = _score_candidate(path, task_id, source, 'ours', data_dir, score_cache)
                final_candidates_by_task[task_id].append(cand)
                report_candidates_by_task[task_id].append(cand)

    final_chosen = {task_id: _pick_best(cands) for task_id, cands in final_candidates_by_task.items()}
    final_files: dict[str, Path] = {}
    for task_id, cand in final_chosen.items():
        if cand is None:
            continue
        dst = final_dir / f'{task_id}.onnx'
        shutil.copy2(cand.path, dst)
        final_files[f'{task_id}.onnx'] = dst
    _write_zip(final_files, out_zip)
    _write_candidate_reports(report_candidates_by_task, final_chosen, report_path, best_source_path)

    final_score = sum(c.stats.estimated_score for c in final_chosen.values() if c and c.stats.valid is True)
    final_validated = sum(1 for c in final_chosen.values() if c and c.stats.valid is True)
    fused_score = float(fusion['fused_score'])
    first_label = str(catalog['bundles'][0]['label']) if catalog['bundles'] else ''
    first_by_task = {
        cand.task_id: cand
        for cands in candidates_by_task.values()
        for cand in cands
        if cand.source == first_label
    }
    replaced = sorted(
        task_id for task_id, cand in final_chosen.items()
        if cand is not None and first_by_task.get(task_id) is not None and cand.sha256 != first_by_task[task_id].sha256
    )
    ours_replaced = sorted(
        task_id for task_id, cand in final_chosen.items()
        if cand is not None and cand.phase == 'ours'
    )
    rewritten = list(fusion['rewritten'])
    gains = []
    for task_id, cand in final_chosen.items():
        if cand is None:
            continue
        baseline_cand = first_by_task.get(task_id) or public_chosen.get(task_id)
        baseline = baseline_cand.stats.estimated_score if baseline_cand else 0.0
        gain = cand.stats.estimated_score - baseline
        if gain > 0:
            gains.append((gain, task_id, cand.source))

    return {
        'baseline_scores': baseline_scores,
        'public_blended_score': public_score,
        'fused_score': fused_score,
        'final_score': final_score,
        'total_validated': final_validated,
        'replaced': replaced,
        'ours_replaced': ours_replaced,
        'rewritten': rewritten,
        'top_gains': sorted(gains, reverse=True)[:20],
        'fusion_rejected': fusion['rejected'],
        'out_zip': str(out_zip),
        'report': str(report_path),
        'fusion_report': str(fusion_report_path),
        'best_source': str(best_source_path),
        'catalog': str(catalog_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--bases', nargs='+', required=True)
    ap.add_argument('--ours', default='submissions')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='submissions/best_blend.zip')
    ap.add_argument('--work-dir', default='submissions/multi_bundle')
    ap.add_argument('--report', default='submissions/multi_blend_report.csv')
    ap.add_argument('--fusion-report', default='submissions/fusion_report.csv')
    ap.add_argument('--best-source', default='submissions/best_source_per_task.csv')
    ap.add_argument('--catalog', default='bundle_catalog.json')
    args = ap.parse_args()
    result = blend_many(
        args.bases,
        args.ours,
        args.data_dir,
        args.out,
        args.work_dir,
        args.report,
        args.fusion_report,
        args.best_source,
        args.catalog,
    )
    print('estimated baseline scores:')
    for label, info in result['baseline_scores'].items():
        print(f'  {label}: {info["score"]:.6f} ({info["validated"]} validated) [{info["path"]}]')
    print(f'estimated blended score: {result["public_blended_score"]:.6f}')
    print(f'estimated fused score: {result["fused_score"]:.6f}')
    print(f'estimated final score: {result["final_score"]:.6f}')
    if result['replaced']:
        shown = ', '.join(result['replaced'][:80])
        suffix = '' if len(result['replaced']) <= 80 else f' ... (+{len(result["replaced"]) - 80} more)'
        print(f'replaced task ids ({len(result["replaced"])}): {shown}{suffix}')
    else:
        print('replaced task ids: (none)')
    print('ours replacement task ids:', ', '.join(result['ours_replaced']) if result['ours_replaced'] else '(none)')
    print('rewritten task ids:', ', '.join(result['rewritten']) if result['rewritten'] else '(none)')
    print('top gains by task:')
    for gain, task_id, source in result['top_gains'][:15]:
        print(f'  {task_id}: +{gain:.6f} via {source}')
    print(f'total validated ONNX count: {result["total_validated"]}')
    print('rejected rewrites:', len(result['fusion_rejected']))
    for row in result['fusion_rejected'][:10]:
        print(f'  {row["task_id"]}: {row["reason"]}')
    print(f'output: {result["out_zip"]}')
    print(f'report: {result["report"]}')
    print(f'fusion report: {result["fusion_report"]}')
    print(f'best source report: {result["best_source"]}')
    print(f'catalog: {result["catalog"]}')


if __name__ == '__main__':
    main()
