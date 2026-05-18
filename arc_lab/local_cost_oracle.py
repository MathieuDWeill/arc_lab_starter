from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, shape_inference

from arc_lab.grid import one_hot_30
from arc_lab.io import iter_pairs, load_task
from arc_lab.make_submission import BANNED_OPS, MAX_BYTES


DTYPE_BYTES = {
    TensorProto.FLOAT: 4,
    TensorProto.UINT8: 1,
    TensorProto.INT8: 1,
    TensorProto.UINT16: 2,
    TensorProto.INT16: 2,
    TensorProto.INT32: 4,
    TensorProto.INT64: 8,
    TensorProto.BOOL: 1,
    TensorProto.FLOAT16: 2,
    TensorProto.DOUBLE: 8,
    TensorProto.UINT32: 4,
    TensorProto.UINT64: 8,
    TensorProto.COMPLEX64: 8,
    TensorProto.COMPLEX128: 16,
    TensorProto.BFLOAT16: 2,
}


@dataclass
class CostStats:
    path: str
    readable: bool
    params: int
    memory: int
    cost: int
    estimated_score: float
    size_bytes: int
    nodes: int
    ops: str
    banned_ops: str
    valid: bool | None = None
    reason: str = ''

    def as_dict(self) -> dict[str, Any]:
        return {
            'path': self.path,
            'readable': self.readable,
            'params': self.params,
            'memory': self.memory,
            'cost': self.cost,
            'estimated_score': f'{self.estimated_score:.6f}',
            'size_bytes': self.size_bytes,
            'nodes': self.nodes,
            'ops': self.ops,
            'banned_ops': self.banned_ops,
            'valid': '' if self.valid is None else str(bool(self.valid)).lower(),
            'reason': self.reason,
        }


def _tensor_numel(dims: list[int | str | None]) -> int:
    total = 1
    for dim in dims:
        if isinstance(dim, int) and dim > 0:
            total *= dim
        else:
            return 0
    return int(total)


def _value_info_shape(value_info) -> tuple[int, list[int | str | None]]:
    tensor_type = value_info.type.tensor_type
    elem_type = int(tensor_type.elem_type)
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField('dim_value'):
            dims.append(int(dim.dim_value))
        elif dim.HasField('dim_param'):
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return elem_type, dims


def _initializer_elements(model: onnx.ModelProto) -> int:
    return int(sum(_tensor_numel(list(init.dims)) for init in model.graph.initializer))


def _static_tensor_memory(model: onnx.ModelProto) -> int:
    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    values = list(inferred.graph.value_info) + list(inferred.graph.output)
    total = 0
    for value in values:
        elem_type, dims = _value_info_shape(value)
        total += _tensor_numel(dims) * DTYPE_BYTES.get(elem_type, 4)
    return int(total)


def _profile_memory(path: Path) -> int:
    """Best-effort ORT profiling memory read; returns 0 when profile has no memory fields."""
    try:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(path.with_suffix('.ort_profile'))
        sess = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        input_name = sess.get_inputs()[0].name
        shape = [1 if not isinstance(d, int) or d <= 0 else d for d in sess.get_inputs()[0].shape]
        x = np.zeros(shape, dtype=np.float32)
        sess.run(None, {input_name: x})
        profile_path = Path(sess.end_profiling())
        try:
            events = json.loads(profile_path.read_text())
        finally:
            profile_path.unlink(missing_ok=True)
    except Exception:
        return 0
    best = 0
    for event in events:
        args = event.get('args') or {}
        for key, value in args.items():
            lowered = str(key).lower()
            if 'memory' not in lowered and 'activation_size' not in lowered and 'output_size' not in lowered:
                continue
            if isinstance(value, (int, float)):
                best = max(best, int(value))
    return best


def cost_model(path: str | Path, run_profile: bool = True) -> CostStats:
    path = Path(path)
    try:
        model = onnx.load(path)
        onnx.checker.check_model(model)
    except Exception as exc:
        return CostStats(str(path), False, 0, 0, 0, 0.0, path.stat().st_size if path.exists() else 0, 0, '', '', reason=f'read_error:{type(exc).__name__}:{exc}')
    ops = [node.op_type for node in model.graph.node]
    params = _initializer_elements(model)
    tensor_memory = _static_tensor_memory(model)
    profile_memory = _profile_memory(path) if run_profile else 0
    memory = max(tensor_memory, profile_memory)
    cost = max(1, int(params + memory))
    banned = '+'.join(sorted(set(ops) & BANNED_OPS))
    reason = ''
    if banned:
        reason = f'banned_ops:{banned}'
    elif path.stat().st_size > MAX_BYTES:
        reason = 'too_large'
    return CostStats(
        path=str(path),
        readable=True,
        params=int(params),
        memory=int(memory),
        cost=cost,
        estimated_score=25.0 - math.log(cost),
        size_bytes=path.stat().st_size,
        nodes=len(ops),
        ops='+'.join(sorted(set(ops))),
        banned_ops=banned,
        reason=reason,
    )


def validate_onnx_on_task(model_path: str | Path, task_path: str | Path) -> tuple[bool, str]:
    try:
        task = load_task(task_path)
        sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            return False, f'bad_io_count:{len(inputs)}:{len(outputs)}'
        input_name = inputs[0].name
        output_name = outputs[0].name
        for idx, pair in enumerate(iter_pairs(task)):
            y = sess.run([output_name], {input_name: one_hot_30(pair['input'])})[0]
            expected = one_hot_30(pair['output'])
            if y.shape != expected.shape:
                return False, f'pair_{idx}:shape:{tuple(y.shape)}'
            if not np.array_equal(y, expected):
                return False, f'pair_{idx}:mismatch'
        return True, 'ok'
    except Exception as exc:
        return False, f'runtime_error:{type(exc).__name__}:{exc}'


def score_path(path: str | Path, task_path: str | Path | None = None, run_profile: bool = True) -> CostStats:
    stats = cost_model(path, run_profile=run_profile)
    if task_path is not None and stats.readable and not stats.banned_ops and stats.size_bytes <= MAX_BYTES:
        stats.valid, validation_reason = validate_onnx_on_task(path, task_path)
        if stats.reason:
            stats.reason += f';validation:{validation_reason}'
        elif not stats.valid:
            stats.reason = validation_reason
        else:
            stats.reason = 'ok'
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx_paths', nargs='+')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='')
    ap.add_argument('--no-profile', action='store_true')
    args = ap.parse_args()
    rows = []
    for item in args.onnx_paths:
        path = Path(item)
        paths = sorted(path.glob('task*.onnx')) if path.is_dir() else [path]
        for model_path in paths:
            task_path = Path(args.data_dir) / f'{model_path.stem}.json'
            stats = score_path(model_path, task_path if task_path.exists() else None, run_profile=not args.no_profile)
            row = {'task_id': model_path.stem, **stats.as_dict()}
            rows.append(row)
    fieldnames = ['task_id', *CostStats('', False, 0, 0, 0, 0.0, 0, 0, '', '').as_dict().keys()]
    if args.out:
        with Path(args.out).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(__import__('sys').stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
