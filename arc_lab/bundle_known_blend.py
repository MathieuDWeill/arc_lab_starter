from __future__ import annotations

import argparse
import csv
import hashlib
import tempfile
import zipfile
from pathlib import Path

from arc_lab.bundle_import import import_bundle
from arc_lab.onnx_fusions import fuse_directory


KONBU17_TASKS = {'task205', 'task308', 'task370', 'task382'}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_map(directory: Path) -> dict[str, Path]:
    return {path.stem: path for path in sorted(directory.glob('task*.onnx'))}


def _write_zip(files: dict[str, Path], out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, arcname=name)


def known_blend(
    afr1ste_zip: str | Path,
    konbu17_zip: str | Path,
    out_zip: str | Path,
    report_path: str | Path,
    fused_zip: str | Path,
    fused_report: str | Path,
    data_dir: str | Path,
    work_dir: str | Path,
) -> dict:
    afr1ste_zip = Path(afr1ste_zip)
    konbu17_zip = Path(konbu17_zip)
    out_zip = Path(out_zip)
    report_path = Path(report_path)
    fused_zip = Path(fused_zip)
    fused_report = Path(fused_report)
    data_dir = Path(data_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=work_dir) as td:
        tmp = Path(td)
        afr_dir = tmp / 'afr1ste'
        kon_dir = tmp / 'konbu17'
        import_bundle(afr1ste_zip, afr_dir, tmp / 'afr1ste_import_report.csv')
        import_bundle(konbu17_zip, kon_dir, tmp / 'konbu17_import_report.csv')
        afr = _model_map(afr_dir)
        kon = _model_map(kon_dir)

        if len(afr) != 400:
            raise ValueError(f'afr1ste bundle has {len(afr)} ONNX files, expected 400')
        missing = sorted(task for task in KONBU17_TASKS if task not in kon)
        if missing:
            raise ValueError(f'konbu17 bundle missing required swaps: {", ".join(missing)}')

        rows: list[dict] = []
        files: dict[str, Path] = {}
        source_by_task: dict[str, str] = {}
        for task_id in sorted(afr):
            source = 'konbu17' if task_id in KONBU17_TASKS else 'afr1ste'
            path = kon[task_id] if source == 'konbu17' else afr[task_id]
            files[f'{task_id}.onnx'] = path
            source_by_task[task_id] = source
            rows.append({
                'task_id': task_id,
                'source': source,
                'file': f'{task_id}.onnx',
                'sha256': _sha256(path),
                'size_bytes': path.stat().st_size,
                'reason': 'known public swap' if source == 'konbu17' else 'baseline afr1ste',
            })

        _write_zip(files, out_zip)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    fused_dir = work_dir / 'known_5740_candidate_fused'
    fusion = fuse_directory(out_zip, data_dir, fused_dir, fused_zip, fused_report)
    with zipfile.ZipFile(out_zip) as z:
        count = len([name for name in z.namelist() if name.endswith('.onnx')])
    with zipfile.ZipFile(fused_zip) as z:
        fused_count = len([name for name in z.namelist() if name.endswith('.onnx')])
    return {
        'out_zip': str(out_zip),
        'fused_zip': str(fused_zip),
        'report': str(report_path),
        'fusion_report': str(fused_report),
        'source_by_task': source_by_task,
        'count': count,
        'fused_count': fused_count,
        'fusion': fusion,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--afr1ste', required=True)
    ap.add_argument('--konbu17', required=True)
    ap.add_argument('--out', default='submissions/known_5740_candidate.zip')
    ap.add_argument('--report', default='submissions/known_blend_report.csv')
    ap.add_argument('--fused-out', default='')
    ap.add_argument('--fusion-report', default='submissions/known_fusion_report.csv')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--work-dir', default='submissions/known_blend_work')
    args = ap.parse_args()
    out_path = Path(args.out)
    fused_out = Path(args.fused_out) if args.fused_out else out_path.with_name(out_path.stem + '_fused.zip')
    result = known_blend(
        args.afr1ste,
        args.konbu17,
        out_path,
        args.report,
        fused_out,
        args.fusion_report,
        args.data_dir,
        args.work_dir,
    )

    print(f'output: {result["out_zip"]}')
    print(f'fused output: {result["fused_zip"]}')
    print(f'report: {result["report"]}')
    print(f'fusion report: {result["fusion_report"]}')
    print('SHA/checks:')
    for task_id in sorted(KONBU17_TASKS):
        print(f'  {task_id} source = {result["source_by_task"].get(task_id)}')
    other_ok = all(source == 'afr1ste' for task_id, source in result['source_by_task'].items() if task_id not in KONBU17_TASKS)
    print(f'  all other tasks source = {"afr1ste" if other_ok else "MISMATCH"}')
    print(f'  total ONNX count = {result["count"]}')
    print(f'  fused ONNX count = {result["fused_count"]}')
    rewritten = result['fusion'].get('rewritten', [])
    print('  fused rewritten task ids = ' + (', '.join(rewritten) if rewritten else '(none)'))


if __name__ == '__main__':
    main()
