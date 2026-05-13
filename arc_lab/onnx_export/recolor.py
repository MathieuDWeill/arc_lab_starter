from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def export_conv1x1_recolor(color_map: Dict[int, int], out_path: str | Path) -> None:
    """Petit réseau ONNX: Conv 1x1 qui transforme les canaux couleur.
    Input/output: [1,10,30,30].
    Pour chaque pixel one-hot, canal out = color_map[canal in].
    """
    out_path = Path(out_path)
    W = np.zeros((10, 10, 1, 1), dtype=np.float32)
    B = np.zeros((10,), dtype=np.float32)
    for cin in range(10):
        cout = int(color_map.get(cin, cin))
        W[cout, cin, 0, 0] = 1.0

    input_info = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
    output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])
    w_init = numpy_helper.from_array(W, name='W')
    b_init = numpy_helper.from_array(B, name='B')
    node = helper.make_node('Conv', ['input', 'W', 'B'], ['output'], name='C', kernel_shape=[1,1])
    graph = helper.make_graph([node], 'recolor', [input_info], [output_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 10)], ir_version=10)
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_path)
