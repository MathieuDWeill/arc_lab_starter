from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import zipfile
from pathlib import Path

from arc_lab.bundle_import import import_bundle
from arc_lab.local_cost_oracle import CostStats, score_path
from arc_lab.make_submission import MAX_BYTES


def _prepare_models(source: Path, tmp_root: Path, label: str) -> Path:
    if source.is_dir():
        return source
    out_dir = tmp_root / label
    import_bundle(source, out_dir, tmp_root / f'{label}_import_report.csv')
    return out_dir


def _model_map(model_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(model_dir.glob('task*.onnx'))}


def _score_for_task(path: Path | None, data_dir: Path, task_id: str, require_runtime: bool) -> CostStats | None:
    if path is None or not path.exists():
        return None
    task_path = data_dir / f'{task_id}.json'
    stats = score_path(path, task_path if task_path.exists() else None)
    if require_runtime and stats.valid is not True:
        return stats
    return stats


def blend_bundles(
    base_bundle: str | Path,
    generated: str | Path,
    data_dir: str | Path,
    out_zip: str | Path,
    report_path: str | Path,
) -> dict:
    base_bundle = Path(base_bundle)
    generated = Path(generated)
    data_dir = Path(data_dir)
    out_zip = Path(out_zip)
    report_path = Path(report_path)
    rows: list[dict] = []
    replaced: list[str] = []
    rejected: list[dict] = []
    gains: list[tuple[float, str]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        base_dir = _prepare_models(base_bundle, tmp_root, 'base')
        generated_dir = _prepare_models(generated, tmp_root, 'generated')
        base_models = _model_map(base_dir)
        generated_models = _model_map(generated_dir)
        all_task_ids = sorted(set(base_models) | set(generated_models))

        before_score = 0.0
        after_score = 0.0
        before_validated = 0
        after_validated = 0
        kept_files: dict[str, Path] = {}

        for task_id in all_task_ids:
            base_path = base_models.get(task_id)
            gen_path = generated_models.get(task_id)
            base_stats = _score_for_task(base_path, data_dir, task_id, require_runtime=False)
            gen_stats = _score_for_task(gen_path, data_dir, task_id, require_runtime=False)
            if base_stats and base_stats.valid is True:
                before_score += base_stats.estimated_score
                before_validated += 1

            decision = 'skip'
            chosen = ''
            reason = ''
            chosen_stats = base_stats
            chosen_path = base_path

            base_readable = bool(base_stats and base_stats.readable and not base_stats.banned_ops and base_stats.size_bytes <= MAX_BYTES)
            gen_readable = bool(gen_stats and gen_stats.readable and not gen_stats.banned_ops and gen_stats.size_bytes <= MAX_BYTES)
            gen_valid = bool(gen_stats and gen_stats.valid is True)

            if base_readable:
                decision = 'keep_base'
                chosen = 'base'
                reason = 'base preserved'
            elif gen_readable and gen_valid:
                decision = 'add_generated'
                chosen = 'generated'
                reason = 'base missing/invalid and generated validates'
                chosen_stats = gen_stats
                chosen_path = gen_path
                replaced.append(task_id)
            elif base_path is not None:
                decision = 'keep_base_unscored'
                chosen = 'base'
                reason = 'base preserved despite local validation/readability issue'

            if base_readable and gen_path is not None:
                if not gen_readable:
                    rejected.append({'task_id': task_id, 'reason': gen_stats.reason if gen_stats else 'generated_missing'})
                elif not gen_valid:
                    rejected.append({'task_id': task_id, 'reason': f'generated_validation_failed:{gen_stats.reason}'})
                elif base_stats and base_stats.valid is not True:
                    decision = 'replace_base'
                    chosen = 'generated'
                    reason = 'generated validates locally; base does not'
                    chosen_stats = gen_stats
                    chosen_path = gen_path
                    replaced.append(task_id)
                elif base_stats and gen_stats.estimated_score > base_stats.estimated_score:
                    decision = 'replace_base'
                    chosen = 'generated'
                    gain = gen_stats.estimated_score - base_stats.estimated_score
                    reason = f'generated score improves by {gain:.6f}'
                    chosen_stats = gen_stats
                    chosen_path = gen_path
                    replaced.append(task_id)
                    gains.append((gain, task_id))
                else:
                    rejected.append({'task_id': task_id, 'reason': 'generated_not_better'})

            if chosen_path is not None:
                kept_files[f'{task_id}.onnx'] = chosen_path
            if chosen_stats and chosen_stats.valid is True:
                after_score += chosen_stats.estimated_score
                after_validated += 1
            rows.append({
                'task_id': task_id,
                'decision': decision,
                'chosen': chosen,
                'base_valid': '' if base_stats is None or base_stats.valid is None else str(base_stats.valid).lower(),
                'generated_valid': '' if gen_stats is None or gen_stats.valid is None else str(gen_stats.valid).lower(),
                'base_score': '' if base_stats is None else f'{base_stats.estimated_score:.6f}',
                'generated_score': '' if gen_stats is None else f'{gen_stats.estimated_score:.6f}',
                'chosen_score': '' if chosen_stats is None else f'{chosen_stats.estimated_score:.6f}',
                'base_cost': '' if base_stats is None else base_stats.cost,
                'generated_cost': '' if gen_stats is None else gen_stats.cost,
                'chosen_size_bytes': '' if chosen_stats is None else chosen_stats.size_bytes,
                'reason': reason,
            })

        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, path in sorted(kept_files.items()):
                z.write(path, arcname=name)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)

    return {
        'baseline_score': before_score,
        'blended_score': after_score,
        'baseline_validated': before_validated,
        'blended_validated': after_validated,
        'replaced': sorted(set(replaced)),
        'top_gains': sorted(gains, reverse=True)[:20],
        'rejected': rejected,
        'out_zip': str(out_zip),
        'report': str(report_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('base_bundle')
    ap.add_argument('generated')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='submissions/blended_submission.zip')
    ap.add_argument('--report', default='submissions/blend_report.csv')
    args = ap.parse_args()
    result = blend_bundles(args.base_bundle, args.generated, args.data_dir, args.out, args.report)
    print(f'estimated baseline score: {result["baseline_score"]:.6f} ({result["baseline_validated"]} validated)')
    print(f'estimated blended score: {result["blended_score"]:.6f} ({result["blended_validated"]} validated)')
    print('replaced task ids:', ', '.join(result['replaced']) if result['replaced'] else '(none)')
    print('top score gains:')
    for gain, task_id in result['top_gains'][:10]:
        print(f'  {task_id}: +{gain:.6f}')
    print('rejected generated models:', len(result['rejected']))
    for row in result['rejected'][:10]:
        print(f'  {row["task_id"]}: {row["reason"]}')
    print(f'output: {result["out_zip"]}')
    print(f'report: {result["report"]}')


if __name__ == '__main__':
    main()
