from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import onnx

from arc_lab.local_cost_oracle import cost_model
from arc_lab.make_submission import BANNED_OPS, MAX_BYTES


TASK_RE = re.compile(r'(task)?(\d{1,3})\.onnx$', re.IGNORECASE)


def _task_name(name: str) -> str | None:
    match = TASK_RE.search(Path(name).name)
    if not match:
        return None
    return f'task{int(match.group(2)):03d}.onnx'


def import_bundle(bundle_path: str | Path, out_dir: str | Path, report_path: str | Path | None = None) -> list[dict]:
    bundle_path = Path(bundle_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: set[str] = set()
    with zipfile.ZipFile(bundle_path) as z:
        for info in sorted(z.infolist(), key=lambda item: item.filename):
            normalized = _task_name(info.filename)
            if normalized is None or info.is_dir():
                continue
            out_path = out_dir / normalized
            row = {
                'bundle': bundle_path.name,
                'source': info.filename,
                'task_id': Path(normalized).stem,
                'file': normalized,
                'path': str(out_path),
                'sha256': '',
                'status': 'skipped',
                'size_bytes': '',
                'nodes': '',
                'ops': '',
                'banned_ops': '',
                'reason': '',
            }
            tmp_path = None
            if normalized in seen:
                row['reason'] = 'duplicate_task_file'
                rows.append(row)
                continue
            seen.add(normalized)
            try:
                with z.open(info) as src, tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as tmp:
                    shutil.copyfileobj(src, tmp)
                    tmp_path = Path(tmp.name)
                model = onnx.load(tmp_path)
                onnx.checker.check_model(model)
                tmp_path.replace(out_path)
                digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
                stats = cost_model(out_path, run_profile=False)
                row.update({
                    'path': str(out_path),
                    'sha256': digest,
                    'status': 'ok' if not stats.banned_ops and stats.size_bytes <= MAX_BYTES else 'invalid',
                    'size_bytes': stats.size_bytes,
                    'nodes': stats.nodes,
                    'ops': stats.ops,
                    'banned_ops': stats.banned_ops,
                    'reason': stats.reason or 'readable',
                })
            except Exception as exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                row['status'] = 'invalid'
                row['reason'] = f'read_error:{type(exc).__name__}:{exc}'
            rows.append(row)
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['bundle', 'source', 'task_id', 'file', 'path', 'sha256', 'status', 'size_bytes', 'nodes', 'ops', 'banned_ops', 'reason'])
            writer.writeheader()
            writer.writerows(rows)
    return rows


def _bundle_label(path: Path) -> str:
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', path.stem).strip('_')
    return stem or 'bundle'


def import_many(bundles: list[str | Path], out_root: str | Path, catalog_path: str | Path) -> dict:
    out_root = Path(out_root)
    catalog_path = Path(catalog_path)
    out_root.mkdir(parents=True, exist_ok=True)
    catalog = {'bundles': [], 'tasks': {}}
    labels_seen: set[str] = set()
    for bundle in bundles:
        bundle_path = Path(bundle)
        label = _bundle_label(bundle_path)
        base_label = label
        suffix = 2
        while label in labels_seen:
            label = f'{base_label}_{suffix}'
            suffix += 1
        labels_seen.add(label)
        out_dir = out_root / label
        report = out_dir / 'import_report.csv'
        rows = import_bundle(bundle_path, out_dir, report)
        ok = sum(1 for row in rows if row['status'] == 'ok')
        catalog['bundles'].append({
            'label': label,
            'path': str(bundle_path),
            'out_dir': str(out_dir),
            'report': str(report),
            'onnx_count': len([row for row in rows if row['file']]),
            'ok_count': ok,
        })
        for row in rows:
            task_id = row.get('task_id')
            if not task_id:
                continue
            entry = {**row, 'bundle_label': label}
            catalog['tasks'].setdefault(task_id, []).append(entry)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(catalog, indent=2, sort_keys=True))
    return catalog


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle', nargs='+')
    ap.add_argument('--out-dir', default='submissions/imported_bundle')
    ap.add_argument('--report', default='')
    ap.add_argument('--catalog', default='bundle_catalog.json')
    args = ap.parse_args()
    if len(args.bundle) == 1:
        report = Path(args.report) if args.report else Path(args.out_dir) / 'import_report.csv'
        rows = import_bundle(args.bundle[0], args.out_dir, report)
        ok = sum(1 for row in rows if row['status'] == 'ok')
        invalid = sum(1 for row in rows if row['status'] == 'invalid')
        print(f'Imported readable ONNX: {ok}')
        print(f'Invalid/skipped ONNX: {invalid}')
        print(f'Output dir: {args.out_dir}')
        print(f'Report: {report}')
        return
    catalog = import_many(args.bundle, args.out_dir, args.catalog)
    total_ok = sum(int(bundle['ok_count']) for bundle in catalog['bundles'])
    print(f'Imported bundles: {len(catalog["bundles"])}')
    print(f'Total readable ONNX: {total_ok}')
    print(f'Catalog: {args.catalog}')
    for bundle in catalog['bundles']:
        print(f'  {bundle["label"]}: {bundle["ok_count"]}/{bundle["onnx_count"]} ok -> {bundle["out_dir"]}')


if __name__ == '__main__':
    main()
