from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference

from arc_lab.grid import one_hot_30
from arc_lab.io import iter_pairs, load_task
from arc_lab.make_submission import BANNED_OPS, MAX_BYTES


FORBIDDEN_OPS = BANNED_OPS | {'If'}
FORBIDDEN_DOMAINS = {'ai.onnx.ml', 'com.microsoft', 'org.pytorch.aten', 'ai.onnx.preview.training'}


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str]
    opset: str = ''
    ir_version: int = 0
    node_count: int = 0
    size_bytes: int = 0
    output_shape: str = ''
    source: str = ''


def _zip_model_names(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        return sorted(name for name in z.namelist() if Path(name).name.startswith('task') and name.endswith('.onnx'))


def _extract_zip(zip_path: Path, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if not name.startswith('task') or not name.endswith('.onnx') or info.is_dir():
                continue
            task_id = Path(name).stem
            out_path = out_dir / name
            with z.open(info) as src, out_path.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            files[task_id] = out_path
    return files


def _type_kind(value) -> str:
    typ = value.type
    if typ.HasField('tensor_type'):
        return 'tensor'
    if typ.HasField('sequence_type'):
        return 'sequence'
    if typ.HasField('map_type'):
        return 'map'
    if typ.HasField('optional_type'):
        return 'optional'
    if typ.HasField('sparse_tensor_type'):
        return 'sparse_tensor'
    return 'unknown'


def _tensor_shape(value) -> tuple[bool, list[int | str | None], str]:
    typ = value.type.tensor_type
    dims: list[int | str | None] = []
    if not typ.HasField('shape'):
        return False, dims, 'missing_shape'
    for dim in typ.shape.dim:
        if dim.HasField('dim_value'):
            val = int(dim.dim_value)
            dims.append(val)
            if val <= 0:
                return False, dims, f'non_positive_dim:{val}'
        elif dim.HasField('dim_param'):
            dims.append(str(dim.dim_param))
            return False, dims, f'symbolic_dim:{dim.dim_param}'
        else:
            dims.append(None)
            return False, dims, 'unknown_dim'
    return True, dims, 'ok'


def _check_value_infos(model: onnx.ModelProto, reasons: list[str]) -> str:
    output_shape = ''
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        kind = _type_kind(value)
        if kind != 'tensor':
            reasons.append(f'non_tensor_value:{value.name}:{kind}')
            continue
        elem_type = int(value.type.tensor_type.elem_type)
        if elem_type == TensorProto.UNDEFINED:
            reasons.append(f'undefined_elem_type:{value.name}')
        ok, dims, reason = _tensor_shape(value)
        if not ok:
            reasons.append(f'bad_shape:{value.name}:{reason}')
        if value in model.graph.output:
            output_shape = 'x'.join(str(d) for d in dims)
    return output_shape


def _check_names(model: onnx.ModelProto, reasons: list[str]) -> None:
    producers: dict[str, str] = {}
    node_names: set[str] = set()

    def add(name: str, where: str) -> None:
        if not name:
            return
        if name in producers:
            reasons.append(f'duplicate_tensor_name:{name}:{producers[name]}:{where}')
        else:
            producers[name] = where

    for value in model.graph.input:
        add(value.name, 'graph_input')
    for init in model.graph.initializer:
        add(init.name, 'initializer')
    for node_idx, node in enumerate(model.graph.node):
        if node.name:
            if node.name in node_names:
                reasons.append(f'duplicate_node_name:{node.name}')
            node_names.add(node.name)
        for output in node.output:
            add(output, f'node_{node_idx}:{node.op_type}')

    input_names = {value.name for value in model.graph.input}
    for init in model.graph.initializer:
        if init.name in input_names:
            reasons.append(f'initializer_also_graph_input:{init.name}')


def _check_initializers(model: onnx.ModelProto, reasons: list[str]) -> None:
    if model.graph.sparse_initializer:
        reasons.append(f'sparse_initializers:{len(model.graph.sparse_initializer)}')
    for init in model.graph.initializer:
        if not init.name:
            reasons.append('initializer_empty_name')
        if int(init.data_type) == TensorProto.UNDEFINED:
            reasons.append(f'initializer_undefined_dtype:{init.name}')
        if any(int(d) < 0 for d in init.dims):
            reasons.append(f'initializer_negative_dim:{init.name}:{list(init.dims)}')
        try:
            arr = numpy_helper.to_array(init)
            expected = int(np.prod(init.dims, dtype=np.int64)) if init.dims else 1
            if arr.size != expected:
                reasons.append(f'initializer_size_mismatch:{init.name}:{arr.size}!={expected}')
        except Exception as exc:
            reasons.append(f'initializer_decode_error:{init.name}:{type(exc).__name__}:{exc}')


def _check_constants(model: onnx.ModelProto, reasons: list[str]) -> None:
    for node_idx, node in enumerate(model.graph.node):
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                reasons.append(f'subgraph_attr:{node_idx}:{node.op_type}:{attr.name}')
            elif attr.type == onnx.AttributeProto.GRAPHS:
                reasons.append(f'subgraphs_attr:{node_idx}:{node.op_type}:{attr.name}')
            elif attr.type == onnx.AttributeProto.SPARSE_TENSOR:
                reasons.append(f'sparse_attr:{node_idx}:{node.op_type}:{attr.name}')
            elif attr.type == onnx.AttributeProto.SPARSE_TENSORS:
                reasons.append(f'sparse_attrs:{node_idx}:{node.op_type}:{attr.name}')
            elif attr.type == onnx.AttributeProto.TENSOR:
                tensor = attr.t
                if int(tensor.data_type) == TensorProto.UNDEFINED:
                    reasons.append(f'constant_undefined_dtype:{node_idx}:{attr.name}')
                if any(int(d) < 0 for d in tensor.dims):
                    reasons.append(f'constant_negative_dim:{node_idx}:{attr.name}:{list(tensor.dims)}')
                try:
                    numpy_helper.to_array(tensor)
                except Exception as exc:
                    reasons.append(f'constant_decode_error:{node_idx}:{attr.name}:{type(exc).__name__}:{exc}')


def _check_ops(model: onnx.ModelProto, max_opset: int, max_ir: int, reasons: list[str]) -> tuple[str, int]:
    if model.ir_version > max_ir:
        reasons.append(f'unsupported_ir:{model.ir_version}>{max_ir}')
    opsets = []
    for opset in model.opset_import:
        domain = opset.domain or ''
        version = int(opset.version)
        opsets.append(f'{domain or "ai.onnx"}:{version}')
        if domain in FORBIDDEN_DOMAINS:
            reasons.append(f'forbidden_opset_domain:{domain}')
        if domain not in {'', 'ai.onnx'}:
            reasons.append(f'unsupported_opset_domain:{domain}')
        if domain in {'', 'ai.onnx'} and version > max_opset:
            reasons.append(f'unsupported_opset:{version}>{max_opset}')
    for node_idx, node in enumerate(model.graph.node):
        domain = node.domain or ''
        if domain in FORBIDDEN_DOMAINS or domain not in {'', 'ai.onnx'}:
            reasons.append(f'forbidden_node_domain:{node_idx}:{node.op_type}:{domain}')
        if node.op_type in FORBIDDEN_OPS:
            reasons.append(f'forbidden_op:{node_idx}:{node.op_type}')
    if model.functions:
        reasons.append(f'functions_present:{len(model.functions)}')
    return '+'.join(opsets), len(model.graph.node)


def _check_io_signature(sess: ort.InferenceSession, reasons: list[str]) -> tuple[str, str]:
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(inputs) != 1:
        reasons.append(f'bad_input_count:{len(inputs)}')
    if len(outputs) != 1:
        reasons.append(f'bad_output_count:{len(outputs)}')
    input_types = {'tensor(float)'}
    output_types = {
        'tensor(float)', 'tensor(float16)', 'tensor(double)',
        'tensor(uint8)', 'tensor(int8)', 'tensor(uint16)', 'tensor(int16)',
        'tensor(uint32)', 'tensor(int32)', 'tensor(uint64)', 'tensor(int64)',
        'tensor(bool)',
    }
    for label, metas in [('input', inputs), ('output', outputs)]:
        if not metas:
            continue
        meta = metas[0]
        allowed = input_types if label == 'input' else output_types
        if meta.type not in allowed:
            reasons.append(f'{label}_unsupported_type:{meta.type}')
        shape = list(meta.shape)
        if shape != [1, 10, 30, 30]:
            reasons.append(f'{label}_shape_not_1x10x30x30:{shape}')
        for dim in shape:
            if not isinstance(dim, int) or dim <= 0:
                reasons.append(f'{label}_dynamic_or_bad_dim:{dim}')
    return (inputs[0].name if inputs else ''), (outputs[0].name if outputs else '')


def _first_example(task_path: Path) -> np.ndarray:
    task = load_task(task_path)
    for pair in iter_pairs(task):
        return one_hot_30(pair['input'])
    raise ValueError('task_has_no_examples')


def _run_ort(path: Path, task_path: Path, reasons: list[str]) -> None:
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(path.with_suffix('.strict_profile'))
    sess = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    input_name, output_name = _check_io_signature(sess, reasons)
    if input_name and output_name:
        y = sess.run([output_name], {input_name: _first_example(task_path)})[0]
        if tuple(y.shape) != (1, 10, 30, 30):
            reasons.append(f'inference_bad_output_shape:{tuple(y.shape)}')
        if not np.all(np.isfinite(y)):
            reasons.append('inference_non_finite_output')
    profile_path = Path(sess.end_profiling())
    try:
        try:
            events = json.loads(profile_path.read_text())
        except Exception as exc:
            reasons.append(f'profiling_json_error:{type(exc).__name__}:{exc}')
            return
        if not isinstance(events, list):
            reasons.append('profiling_not_list')
        for idx, event in enumerate(events[:10]):
            if not isinstance(event, dict) or 'name' not in event:
                reasons.append(f'profiling_malformed_event:{idx}')
                break
    finally:
        profile_path.unlink(missing_ok=True)


def validate_model(path: Path, task_path: Path, max_opset: int, max_ir: int) -> ValidationResult:
    reasons: list[str] = []
    model = None
    try:
        model = onnx.load(path)
    except Exception as exc:
        return ValidationResult(False, [f'onnx_load_error:{type(exc).__name__}:{exc}'], size_bytes=path.stat().st_size if path.exists() else 0)
    opset, node_count = _check_ops(model, max_opset, max_ir, reasons)
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as exc:
        reasons.append(f'checker_full_error:{type(exc).__name__}:{exc}')
    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=True)
        output_shape = _check_value_infos(inferred, reasons)
    except Exception as exc:
        output_shape = ''
        reasons.append(f'shape_inference_strict_error:{type(exc).__name__}:{exc}')
        _check_value_infos(model, reasons)
    _check_names(model, reasons)
    _check_initializers(model, reasons)
    _check_constants(model, reasons)
    if path.stat().st_size > MAX_BYTES:
        reasons.append(f'too_large:{path.stat().st_size}>{MAX_BYTES}')
    try:
        _run_ort(path, task_path, reasons)
    except Exception as exc:
        reasons.append(f'ort_error:{type(exc).__name__}:{exc}')
    return ValidationResult(
        ok=not reasons,
        reasons=reasons,
        opset=opset,
        ir_version=int(model.ir_version),
        node_count=node_count,
        size_bytes=path.stat().st_size,
        output_shape=output_shape,
    )


def _has_duplicate_node_names(model: onnx.ModelProto) -> bool:
    seen: set[str] = set()
    for node in model.graph.node:
        if not node.name:
            continue
        if node.name in seen:
            return True
        seen.add(node.name)
    return False


def _attempt_structural_repair(path: Path, out_path: Path, max_ir: int) -> tuple[bool, str]:
    try:
        model = onnx.load(path)
    except Exception as exc:
        return False, f'repair_load_error:{type(exc).__name__}:{exc}'
    changed = False
    repairs: list[str] = []
    if _has_duplicate_node_names(model):
        for node in model.graph.node:
            node.name = ''
        changed = True
        repairs.append('cleared_node_names')
    if model.ir_version > max_ir:
        model.ir_version = max_ir
        changed = True
        repairs.append(f'downgraded_ir_to_{max_ir}')
    if not changed:
        return False, 'no_structural_repair_available'
    try:
        onnx.checker.check_model(model, full_check=True)
        shape_inference.infer_shapes(model, strict_mode=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, out_path)
        return True, '+'.join(repairs)
    except Exception as exc:
        return False, f'repair_check_error:{type(exc).__name__}:{exc}'


def _write_zip(files: dict[str, Path], out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for task_id, path in sorted(files.items()):
            z.write(path, arcname=f'{task_id}.onnx')


def strict_validate_zip(
    zip_path: str | Path,
    data_dir: str | Path,
    out_zip: str | Path,
    report_path: str | Path,
    fallback_zip: str | Path | None = None,
    max_opset: int = 20,
    max_ir: int = 10,
) -> dict:
    zip_path = Path(zip_path)
    data_dir = Path(data_dir)
    out_zip = Path(out_zip)
    report_path = Path(report_path)
    fallback_zip = Path(fallback_zip) if fallback_zip else None
    rows: list[dict[str, str | int]] = []
    fixed_files: dict[str, Path] = {}
    failing: list[tuple[str, str]] = []
    repaired: list[str] = []
    removed: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_dir = tmp / 'main'
        fallback_dir = tmp / 'fallback'
        repaired_dir = tmp / 'repaired'
        main_files = _extract_zip(zip_path, main_dir)
        fallback_files = _extract_zip(fallback_zip, fallback_dir) if fallback_zip and fallback_zip.exists() else {}

        expected = {f'task{i:03d}' for i in range(1, 401)}
        for task_id in sorted(expected):
            task_path = data_dir / f'{task_id}.json'
            candidate = main_files.get(task_id)
            status = 'missing'
            decision = 'remove'
            source = 'none'
            result = ValidationResult(False, ['missing_model'])

            if candidate is not None and task_path.exists():
                result = validate_model(candidate, task_path, max_opset, max_ir)
                source = 'input'
                if result.ok:
                    fixed_files[task_id] = candidate
                    status = 'ok'
                    decision = 'keep'
                else:
                    failing.append((task_id, ';'.join(result.reasons)))
                    repaired_path = repaired_dir / f'{task_id}.onnx'
                    repair_ok, repair_reason = _attempt_structural_repair(candidate, repaired_path, max_ir)
                    if repair_ok:
                        repaired_result = validate_model(repaired_path, task_path, max_opset, max_ir)
                        if repaired_result.ok:
                            fixed_files[task_id] = repaired_path
                            repaired.append(task_id)
                            status = 'repaired'
                            decision = f'structural_repair:{repair_reason}'
                            source = 'repaired_input'
                            result = repaired_result
                            rows.append({
                                'task_id': task_id,
                                'status': 'input_failed_repaired',
                                'decision': decision,
                                'source': 'input',
                                'ok': 'false',
                                'reasons': repair_reason,
                                'opset': result.opset,
                                'ir_version': result.ir_version,
                                'node_count': result.node_count,
                                'size_bytes': result.size_bytes,
                                'output_shape': result.output_shape,
                            })
                            rows.append({
                                'task_id': task_id,
                                'status': status,
                                'decision': decision,
                                'source': source,
                                'ok': str(result.ok).lower(),
                                'reasons': ';'.join(result.reasons),
                                'opset': result.opset,
                                'ir_version': result.ir_version,
                                'node_count': result.node_count,
                                'size_bytes': result.size_bytes,
                                'output_shape': result.output_shape,
                            })
                            continue
                        rows.append({
                            'task_id': task_id,
                            'status': 'repair_failed',
                            'decision': f'structural_repair:{repair_reason}',
                            'source': 'repaired_input',
                            'ok': 'false',
                            'reasons': ';'.join(repaired_result.reasons),
                            'opset': repaired_result.opset,
                            'ir_version': repaired_result.ir_version,
                            'node_count': repaired_result.node_count,
                            'size_bytes': repaired_result.size_bytes,
                            'output_shape': repaired_result.output_shape,
                        })
                    fallback = fallback_files.get(task_id)
                    if fallback is not None:
                        fallback_result = validate_model(fallback, task_path, max_opset, max_ir)
                        if fallback_result.ok:
                            fixed_files[task_id] = fallback
                            repaired.append(task_id)
                            status = 'repaired'
                            decision = 'fallback_non_fused'
                            source = 'fallback'
                            result = fallback_result
                        else:
                            removed.append(task_id)
                            status = 'removed'
                            decision = 'drop_invalid'
                            rows.append({
                                'task_id': task_id,
                                'status': 'fallback_failed',
                                'decision': decision,
                                'source': 'fallback',
                                'ok': 'false',
                                'reasons': ';'.join(fallback_result.reasons),
                                'opset': fallback_result.opset,
                                'ir_version': fallback_result.ir_version,
                                'node_count': fallback_result.node_count,
                                'size_bytes': fallback_result.size_bytes,
                                'output_shape': fallback_result.output_shape,
                            })
                    else:
                        removed.append(task_id)
                        status = 'removed'
                        decision = 'drop_invalid'
            elif not task_path.exists():
                result = ValidationResult(False, ['missing_task_json'])
                removed.append(task_id)
                status = 'removed'
            else:
                fallback = fallback_files.get(task_id)
                if fallback is not None and task_path.exists():
                    fallback_result = validate_model(fallback, task_path, max_opset, max_ir)
                    if fallback_result.ok:
                        fixed_files[task_id] = fallback
                        repaired.append(task_id)
                        status = 'repaired'
                        decision = 'fallback_missing_input'
                        source = 'fallback'
                        result = fallback_result
                    else:
                        result = fallback_result
                        removed.append(task_id)
                        status = 'removed'
                else:
                    removed.append(task_id)

            rows.append({
                'task_id': task_id,
                'status': status,
                'decision': decision,
                'source': source,
                'ok': str(result.ok).lower(),
                'reasons': ';'.join(result.reasons),
                'opset': result.opset,
                'ir_version': result.ir_version,
                'node_count': result.node_count,
                'size_bytes': result.size_bytes,
                'output_shape': result.output_shape,
            })

        _write_zip(fixed_files, out_zip)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'task_id', 'status', 'decision', 'source', 'ok', 'reasons',
            'opset', 'ir_version', 'node_count', 'size_bytes', 'output_shape',
        ])
        writer.writeheader()
        writer.writerows(rows)

    return {
        'input_count': len(_zip_model_names(zip_path)),
        'fixed_count': len(fixed_files),
        'failing': failing,
        'repaired': repaired,
        'removed': removed,
        'out_zip': str(out_zip),
        'report': str(report_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('zip_path', nargs='?', default='submissions/known_5740_candidate_fused.zip')
    ap.add_argument('--fallback', default='submissions/known_5740_candidate.zip')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='submissions/known_5740_candidate_fixed.zip')
    ap.add_argument('--report', default='submissions/kaggle_validation_report.csv')
    ap.add_argument('--max-opset', type=int, default=20)
    ap.add_argument('--max-ir', type=int, default=10)
    args = ap.parse_args()

    result = strict_validate_zip(
        args.zip_path,
        args.data_dir,
        args.out,
        args.report,
        fallback_zip=args.fallback,
        max_opset=args.max_opset,
        max_ir=args.max_ir,
    )
    print(f'Input ONNX count: {result["input_count"]}')
    print(f'Fixed ONNX count: {result["fixed_count"]}')
    print(f'Failing input task ids: {", ".join(task for task, _ in result["failing"]) or "(none)"}')
    for task_id, reason in result['failing'][:50]:
        print(f'  {task_id}: {reason}')
    print(f'Repaired: {", ".join(result["repaired"]) or "(none)"}')
    print(f'Removed: {", ".join(result["removed"]) or "(none)"}')
    print(f'Output zip: {result["out_zip"]}')
    print(f'Report: {result["report"]}')


if __name__ == '__main__':
    main()
