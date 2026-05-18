from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from arc_lab.bundle_import import import_bundle
from arc_lab.local_cost_oracle import score_path, validate_onnx_on_task


def _prepare_models(source: Path, tmp_root: Path) -> Path:
    if source.is_dir():
        return source
    out_dir = tmp_root / 'input'
    import_bundle(source, out_dir, tmp_root / 'import_report.csv')
    return out_dir


def _initializer_map(model: onnx.ModelProto) -> dict[str, onnx.TensorProto]:
    return {init.name: init for init in model.graph.initializer}


def _node_attr_int(node: onnx.NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _node_attr_ints(node: onnx.NodeProto, name: str) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in attr.ints]
    return None


def _axes_for_node(node: onnx.NodeProto, init_map: dict[str, onnx.TensorProto]) -> list[int] | None:
    if len(node.input) >= 2 and node.input[1] in init_map:
        arr = numpy_helper.to_array(init_map[node.input[1]])
        return [int(v) for v in arr.ravel().tolist()]
    return _node_attr_ints(node, 'axes')


def _single_consumers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    return consumers


def _replace_all_inputs(model: onnx.ModelProto, old: str, new: str) -> None:
    for node in model.graph.node:
        for idx, name in enumerate(node.input):
            if name == old:
                node.input[idx] = new
    for output in model.graph.output:
        if output.name == old:
            output.name = new


def _remove_nodes(model: onnx.ModelProto, remove: set[int]) -> None:
    kept = [node for node in model.graph.node if id(node) not in remove]
    del model.graph.node[:]
    model.graph.node.extend(kept)


def fuse_cast_chains(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    consumers = _single_consumers(model)
    removed: set[int] = set()
    rewrites = 0
    for node in list(model.graph.node):
        if node.op_type != 'Cast' or not node.output:
            continue
        users = consumers.get(node.output[0], [])
        if len(users) != 1:
            continue
        user = users[0]
        if user.op_type != 'Cast' or not user.output:
            continue
        first_to = _node_attr_int(node, 'to', -1)
        second_to = _node_attr_int(user, 'to', -2)
        if first_to != second_to:
            continue
        _replace_all_inputs(model, user.output[0], node.output[0])
        removed.add(id(user))
        rewrites += 1
    if removed:
        _remove_nodes(model, removed)
    return model, rewrites


def fuse_reducesum_chains(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    init_map = _initializer_map(model)
    consumers = _single_consumers(model)
    removed: set[int] = set()
    rewrites = 0
    for node in list(model.graph.node):
        if node.op_type != 'ReduceSum' or not node.output:
            continue
        users = consumers.get(node.output[0], [])
        if len(users) != 1:
            continue
        user = users[0]
        if user.op_type != 'ReduceSum' or not user.output:
            continue
        if _node_attr_int(node, 'keepdims', 1) != 1 or _node_attr_int(user, 'keepdims', 1) != 1:
            continue
        axes_a = _axes_for_node(node, init_map)
        axes_b = _axes_for_node(user, init_map)
        if axes_a is None or axes_b is None:
            continue
        axes = sorted(set(axes_a + axes_b))
        if len(axes) == len(axes_a) and set(axes) == set(axes_a):
            continue
        user_id = id(user)
        node.output[0] = user.output[0]
        if len(node.input) >= 2:
            axes_name = node.input[1]
            for init in model.graph.initializer:
                if init.name == axes_name:
                    init.CopyFrom(numpy_helper.from_array(np.asarray(axes, dtype=np.int64), name=axes_name))
                    break
        else:
            del node.attribute[:]
            node.attribute.extend([helper.make_attribute('axes', axes), helper.make_attribute('keepdims', 1)])
        removed.add(user_id)
        rewrites += 1
    if removed:
        _remove_nodes(model, removed)
    return model, rewrites


def remove_unused_initializers(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    used = set()
    for node in model.graph.node:
        used.update(name for name in node.input if name)
    used.update(value.name for value in model.graph.output)
    kept = [init for init in model.graph.initializer if init.name in used]
    removed = len(model.graph.initializer) - len(kept)
    if removed:
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
    return model, removed


DEAD_REMOVABLE_OPS = {'Constant', 'Shape', 'Cast', 'Identity', 'Reshape'}


def _consumed_tensor_names(model: onnx.ModelProto) -> set[str]:
    consumed = set(value.name for value in model.graph.output)
    for node in model.graph.node:
        consumed.update(name for name in node.input if name)
    return consumed


def remove_dead_safe_nodes(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    removed = 0
    changed = True
    while changed:
        changed = False
        consumed = _consumed_tensor_names(model)
        remove: set[int] = set()
        for node in model.graph.node:
            if node.op_type not in DEAD_REMOVABLE_OPS:
                continue
            if node.output and all(output not in consumed for output in node.output):
                remove.add(id(node))
        if remove:
            _remove_nodes(model, remove)
            removed += len(remove)
            changed = True
    return model, removed


def fold_identity_chains(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    removed: set[int] = set()
    rewrites = 0
    graph_inputs = {value.name for value in model.graph.input}
    for node in list(model.graph.node):
        if node.op_type != 'Identity' or len(node.input) != 1 or len(node.output) != 1:
            continue
        src, dst = node.input[0], node.output[0]
        if not src or not dst or dst in graph_inputs:
            continue
        _replace_all_inputs(model, dst, src)
        removed.add(id(node))
        rewrites += 1
    if removed:
        _remove_nodes(model, removed)
    return model, rewrites


def remove_unused_graph_inputs(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.load_from_string(model.SerializeToString())
    used = set()
    for node in model.graph.node:
        used.update(name for name in node.input if name)
    used.update(value.name for value in model.graph.output)
    initializers = {init.name for init in model.graph.initializer}
    kept = [value for value in model.graph.input if value.name in used or value.name not in initializers]
    # Keep at least one graph input for Kaggle's one-input contract.
    if not kept and model.graph.input:
        kept = [model.graph.input[0]]
    removed = len(model.graph.input) - len(kept)
    if removed:
        del model.graph.input[:]
        model.graph.input.extend(kept)
    return model, removed


def apply_dead_cleanup(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    total = 0
    model, count = fold_identity_chains(model)
    total += count
    model, count = remove_dead_safe_nodes(model)
    total += count
    model, count = remove_unused_initializers(model)
    total += count
    model, count = remove_unused_graph_inputs(model)
    total += count
    return model, total


def apply_fusions(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    total = 0
    model, count = fuse_cast_chains(model)
    total += count
    model, count = fuse_reducesum_chains(model)
    total += count
    model, count = remove_unused_initializers(model)
    total += count
    return model, total


def _same_outputs(a_path: Path, b_path: Path) -> bool:
    try:
        sess_a = ort.InferenceSession(str(a_path), providers=['CPUExecutionProvider'])
        sess_b = ort.InferenceSession(str(b_path), providers=['CPUExecutionProvider'])
        input_a = sess_a.get_inputs()[0].name
        input_b = sess_b.get_inputs()[0].name
        output_a = sess_a.get_outputs()[0].name
        output_b = sess_b.get_outputs()[0].name
        samples = [
            np.zeros((1, 10, 30, 30), dtype=np.float32),
            np.eye(10, dtype=np.float32).reshape(1, 10, 10, 1).repeat(30, axis=2).repeat(30, axis=3)[:, :, :30, :30],
        ]
        rng = np.random.default_rng(0)
        arr = np.zeros((1, 10, 30, 30), dtype=np.float32)
        labels = rng.integers(0, 10, size=(30, 30))
        for r in range(30):
            for c in range(30):
                arr[0, labels[r, c], r, c] = 1.0
        samples.append(arr)
        for sample in samples:
            ya = sess_a.run([output_a], {input_a: sample})[0]
            yb = sess_b.run([output_b], {input_b: sample})[0]
            if not np.array_equal(ya, yb):
                return False
        return True
    except Exception:
        return False


def fuse_directory(
    source: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    out_zip: str | Path | None,
    report_path: str | Path,
    dead_cleanup_only: bool = False,
) -> dict:
    source = Path(source)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    report_path = Path(report_path)
    rows: list[dict] = []
    rewritten: list[str] = []
    rejected: list[dict] = []
    gains: list[tuple[float, str]] = []
    baseline_score = 0.0
    fused_score = 0.0

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        input_dir = _prepare_models(source, tmp_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(input_dir.glob('task*.onnx')):
            task_id = path.stem
            task_path = data_dir / f'{task_id}.json'
            before = score_path(path, task_path if task_path.exists() else None)
            if before.valid is True:
                baseline_score += before.estimated_score
            decision = 'keep_original'
            reason = ''
            chosen = path
            after = before
            try:
                if before.valid is not True:
                    raise ValueError(f'original_not_locally_valid:{before.reason}')
                model = onnx.load(path)
                fused, rewrite_count = apply_dead_cleanup(model) if dead_cleanup_only else apply_fusions(model)
                if rewrite_count == 0:
                    raise ValueError('no_rewrite_candidate')
                fused_path = tmp_root / f'{task_id}.fused.onnx'
                onnx.checker.check_model(fused)
                onnx.save(fused, fused_path)
                if not _same_outputs(path, fused_path):
                    raise ValueError('rewrite_changed_outputs_on_samples')
                valid, validation_reason = validate_onnx_on_task(fused_path, task_path)
                if not valid:
                    raise ValueError(f'fused_validation_failed:{validation_reason}')
                candidate = score_path(fused_path, task_path)
                if candidate.estimated_score <= before.estimated_score:
                    raise ValueError('score_not_improved')
                decision = 'rewrite'
                reason = f'{rewrite_count} graph rewrites improved score'
                chosen = fused_path
                after = candidate
                rewritten.append(task_id)
                gains.append((candidate.estimated_score - before.estimated_score, task_id))
            except Exception as exc:
                reason = str(exc)
                if 'no_rewrite_candidate' not in reason:
                    rejected.append({'task_id': task_id, 'reason': reason})
            if after.valid is True:
                fused_score += after.estimated_score
            out_path = out_dir / f'{task_id}.onnx'
            shutil.copy2(chosen, out_path)
            rows.append({
                'task_id': task_id,
                'decision': decision,
                'before_score': f'{before.estimated_score:.6f}',
                'after_score': f'{after.estimated_score:.6f}',
                'gain': f'{after.estimated_score - before.estimated_score:.6f}',
                'before_cost': before.cost,
                'after_cost': after.cost,
                'before_size': before.size_bytes,
                'after_size': after.size_bytes,
                'reason': reason,
            })
    if out_zip is not None:
        out_zip = Path(out_zip)
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out_dir.glob('task*.onnx')):
                z.write(path, arcname=path.name)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return {
        'baseline_score': baseline_score,
        'fused_score': fused_score,
        'rewritten': rewritten,
        'top_gains': sorted(gains, reverse=True)[:20],
        'rejected': rejected,
        'report': str(report_path),
        'out_dir': str(out_dir),
        'out_zip': '' if out_zip is None else str(out_zip),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out-dir', default='submissions/fused')
    ap.add_argument('--out-zip', default='submissions/fused_submission.zip')
    ap.add_argument('--report', default='submissions/fusion_report.csv')
    ap.add_argument('--dead-cleanup-only', action='store_true')
    args = ap.parse_args()
    result = fuse_directory(args.source, args.data_dir, args.out_dir, args.out_zip, args.report, dead_cleanup_only=args.dead_cleanup_only)
    print(f'estimated input score: {result["baseline_score"]:.6f}')
    print(f'estimated fused score: {result["fused_score"]:.6f}')
    print('rewritten task ids:', ', '.join(result['rewritten']) if result['rewritten'] else '(none)')
    print('top score gains:')
    for gain, task_id in result['top_gains'][:10]:
        print(f'  {task_id}: +{gain:.6f}')
    print('rejected rewrites:', len(result['rejected']))
    for row in result['rejected'][:10]:
        print(f'  {row["task_id"]}: {row["reason"]}')
    print(f'output dir: {result["out_dir"]}')
    print(f'output zip: {result["out_zip"]}')
    print(f'report: {result["report"]}')


if __name__ == '__main__':
    main()
