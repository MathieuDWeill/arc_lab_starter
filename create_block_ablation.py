from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import onnx
from onnx import TensorProto, helper


TASKS_PER_BLOCK = 40
TOTAL_TASKS = 400


def _task_name(index: int) -> str:
    return f'task{index:03d}.onnx'


def _write_identity_fallback(path: Path) -> None:
    input_info = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
    output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])
    node = helper.make_node('Identity', ['input'], ['output'])
    graph = helper.make_graph([node], 'fallback_identity', [input_info], [output_info], [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 9)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def _read_baseline(zip_path: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name.startswith('task') or not name.endswith('.onnx'):
                continue
            files[name] = z.read(info)
    missing = [_task_name(i) for i in range(1, TOTAL_TASKS + 1) if _task_name(i) not in files]
    if missing:
        raise ValueError(f'baseline missing {len(missing)} task ONNX files: {", ".join(missing[:10])}')
    if len(files) != TOTAL_TASKS:
        raise ValueError(f'baseline has {len(files)} ONNX files, expected {TOTAL_TASKS}')
    return files


def create_block_zips(baseline_zip: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = _read_baseline(baseline_zip)
    with tempfile.TemporaryDirectory() as td:
        fallback_path = Path(td) / 'fallback.onnx'
        _write_identity_fallback(fallback_path)
        fallback_bytes = fallback_path.read_bytes()

    outputs: list[Path] = []
    for block in range(10):
        start = block * TASKS_PER_BLOCK + 1
        end = start + TASKS_PER_BLOCK - 1
        ablated = {_task_name(i) for i in range(start, end + 1)}
        out_zip = out_dir / f'block_{block:02d}.zip'
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for index in range(1, TOTAL_TASKS + 1):
                name = _task_name(index)
                z.writestr(name, fallback_bytes if name in ablated else baseline[name])
        outputs.append(out_zip)
    return outputs


def write_submit_commands(out_dir: Path, command_path: Path, competition: str) -> None:
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', '']
    for block in range(10):
        lines.append(f'cp {out_dir}/block_{block:02d}.zip submission.zip')
        lines.append(f'kaggle competitions submit {competition} -f submission.zip -m "block ablation {block:02d}"')
        lines.append('')
    command_path.write_text('\n'.join(lines))
    command_path.chmod(0o755)


def strict_validate(zip_path: Path, report_path: Path, data_dir: Path) -> bool:
    cmd = [
        sys.executable,
        '-m',
        'arc_lab.kaggle_strict_validate',
        str(zip_path),
        '--fallback',
        '',
        '--data-dir',
        str(data_dir),
        '--out',
        str(zip_path.with_suffix('.strict_repacked.zip')),
        '--report',
        str(report_path),
        '--max-opset',
        '20',
        '--max-ir',
        '10',
    ]
    result = subprocess.run(cmd, text=True, capture_output=True)
    (report_path.with_suffix('.stdout.txt')).write_text(result.stdout + result.stderr)
    return result.returncode == 0 and 'Failing input task ids: (none)' in result.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', default='submissions/submission.zip')
    parser.add_argument('--out-dir', default='submissions/block_ablation')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--competition', default='neurogolf-2026')
    parser.add_argument('--skip-validation', action='store_true')
    args = parser.parse_args()

    baseline_zip = Path(args.baseline)
    out_dir = Path(args.out_dir)
    outputs = create_block_zips(baseline_zip, out_dir)
    command_path = out_dir / 'submit_commands.sh'
    write_submit_commands(out_dir, command_path, args.competition)

    passed = 0
    if not args.skip_validation:
        for zip_path in outputs:
            block = zip_path.stem.split('_')[-1]
            report_path = out_dir / f'block_{block}_strict_report.csv'
            if strict_validate(zip_path, report_path, Path(args.data_dir)):
                passed += 1
    print('Generated block ablation zips:')
    for path in outputs:
        print(path)
    print(f'Submit commands: {command_path}')
    if args.skip_validation:
        print('Strict validation: skipped')
    else:
        print(f'Strict validation passed: {passed}/{len(outputs)}')


if __name__ == '__main__':
    main()
