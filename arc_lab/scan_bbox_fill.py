"""Test: Does the existing gravity exporter at h=30,w=30 work for variable-size inputs?"""
from pathlib import Path
import numpy as np
from arc_lab.io import load_task, iter_pairs
from arc_lab.grid import one_hot_30
from arc_lab.onnx_export.spatial import export_spatial_transform
import onnxruntime as ort
import tempfile

task = load_task(Path('data/task032.json'))

# Export gravity compact with h=30, w=30
params = {'kind': 'gravity_compact', 'h': 30, 'w': 30, 'direction': 'down'}
with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
    onnx_path = f.name
export_spatial_transform(params, onnx_path)

sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

for idx, pair in enumerate(iter_pairs(task)):
    x = one_hot_30(pair['input'])
    y = sess.run(None, {'input': x})[0]
    expected = one_hot_30(pair['output'])
    match = np.array_equal(y, expected)
    print(f"pair {idx}: match={match}")
    if not match:
        # Check where they differ
        diff = np.count_nonzero(y != expected)
        print(f"  diff pixels: {diff}")
        # Show shapes
        inp = np.asarray(pair['input'])
        print(f"  input shape: {inp.shape}")

print(f"\nONNX file size: {Path(onnx_path).stat().st_size}")
import os; os.unlink(onnx_path)
