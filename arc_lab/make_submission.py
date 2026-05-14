from __future__ import annotations
import argparse, csv, importlib, sys, zipfile, tempfile
from collections import Counter
from pathlib import Path
import onnx
from arc_lab.diagnostics import nearest_failed_rule, select_candidates
from arc_lab.io import load_task, list_task_files
from arc_lab.rules import FINDERS
from arc_lab.onnx_export import export_conv1x1_recolor, export_spatial_transform

BANNED_OPS = {'Loop', 'Scan', 'NonZero', 'Unique', 'Script', 'Function', 'Compress'}
MAX_BYTES = 1_440_000


def _export(found, out_path: Path) -> None:
    if found.export_kind == 'conv1x1_recolor':
        export_conv1x1_recolor(found.params['color_map'], out_path)
    elif found.export_kind in {'spatial', 'flood_fill_regions'}:
        export_spatial_transform(found.params, out_path)
    else:
        raise ValueError(f'No ONNX exporter for {found.export_kind}')


def _onnx_stats(path: Path) -> tuple[int, int, str, str]:
    model = onnx.load(path)
    ops = [n.op_type for n in model.graph.node]
    banned = sorted(set(ops) & BANNED_OPS)
    return path.stat().st_size, len(ops), '+'.join(sorted(set(ops))), '+'.join(banned)


def _try_official_validator(data_dir: Path, zip_path: Path) -> str:
    utils_dir = data_dir / 'neurogolf_utils'
    if not utils_dir.exists():
        return 'not_found'
    sys.path.insert(0, str(utils_dir))
    try:
        mod = importlib.import_module('neurogolf_utils')
    except Exception as exc:
        return f'import_error:{type(exc).__name__}'
    for name in ('validate_submission', 'validate_submission_zip', 'validate'):
        fn = getattr(mod, name, None)
        if callable(fn):
            try:
                fn(str(zip_path))
                return f'ok:{name}'
            except TypeError:
                try:
                    fn(str(zip_path), str(data_dir))
                    return f'ok:{name}'
                except Exception as exc:
                    return f'failed:{name}:{type(exc).__name__}'
            except Exception as exc:
                return f'failed:{name}:{type(exc).__name__}'
    return 'no_known_entrypoint'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--out', default='submissions/submission.zip')
    ap.add_argument('--report', default='submissions/report.csv')
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    out_zip = Path(args.out)
    report_path = Path(args.report)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    made = []
    rows = []
    counts = Counter()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for path in list_task_files(data_dir):
            task = load_task(path)
            found, diagnostic = select_candidates(task, FINDERS)
            near_rule, near_idx = nearest_failed_rule(task)
            if not found:
                counts['skipped'] += 1
                rows.append({
                    'task': path.stem,
                    'file': '',
                    'rule': '',
                    'export_kind': '',
                    'size_bytes': '',
                    'nodes': '',
                    'ops': '',
                    'status': 'skipped',
                    'reason': 'no exportable rule matched train+test+arc-gen',
                    'diagnostic_rule': diagnostic.name if diagnostic else '',
                    'why_not_exported': f'no safe exporter for export_kind={diagnostic.export_kind}' if diagnostic else '',
                    'nearest_failed_rule': near_rule,
                    'first_failing_pair_index': near_idx,
                })
                continue
            onnx_name = path.stem + '.onnx'
            onnx_path = td / onnx_name
            _export(found, onnx_path)
            size, nodes, ops, banned = _onnx_stats(onnx_path)
            status = 'ok'
            if banned:
                status = f'banned_ops:{banned}'
            elif size > MAX_BYTES:
                status = 'too_large'
            if status != 'ok':
                counts[status] += 1
                rows.append({
                    'task': path.stem,
                    'file': onnx_name,
                    'rule': found.name,
                    'export_kind': found.export_kind,
                    'size_bytes': size,
                    'nodes': nodes,
                    'ops': ops,
                    'status': status,
                    'reason': found.reason or found.params.get('reason', ''),
                    'diagnostic_rule': diagnostic.name if diagnostic else '',
                    'why_not_exported': status,
                    'nearest_failed_rule': near_rule,
                    'first_failing_pair_index': near_idx,
                })
                continue
            made.append(onnx_name)
            counts[found.name] += 1
            rows.append({
                'task': path.stem,
                'file': onnx_name,
                'rule': found.name,
                'export_kind': found.export_kind,
                'size_bytes': size,
                'nodes': nodes,
                'ops': ops,
                'status': status,
                'reason': found.reason or found.params.get('reason', ''),
                'diagnostic_rule': diagnostic.name if diagnostic else '',
                'why_not_exported': '',
                'nearest_failed_rule': near_rule,
                'first_failing_pair_index': near_idx,
            })
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name in made:
                z.write(td / name, arcname=name)
    with report_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'task', 'file', 'rule', 'export_kind', 'size_bytes', 'nodes',
            'ops', 'status', 'reason', 'diagnostic_rule', 'why_not_exported',
            'nearest_failed_rule', 'first_failing_pair_index',
        ])
        writer.writeheader()
        writer.writerows(rows)
    official = _try_official_validator(data_dir, out_zip)
    print(f'Créé: {out_zip}')
    print(f'Rapport: {report_path}')
    print(f'ONNX inclus: {len(made)}')
    if made:
        print('Premiers fichiers:', ', '.join(made[:20]))
    print(f'Tâches ignorées: {counts["skipped"]}')
    print(f'Validateur officiel: {official}')
    if counts:
        print('Règles:', ', '.join(f'{k}={v}' for k, v in counts.most_common() if k != 'skipped'))

if __name__ == '__main__':
    main()
