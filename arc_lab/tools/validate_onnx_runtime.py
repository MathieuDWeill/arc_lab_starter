from __future__ import annotations
import argparse
import numpy as np
import onnxruntime as ort
from arc_lab.io import load_task, iter_pairs
from arc_lab.grid import one_hot_30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task_json')
    ap.add_argument('model_onnx')
    args = ap.parse_args()
    task = load_task(args.task_json)
    sess = ort.InferenceSession(args.model_onnx, providers=['CPUExecutionProvider'])
    failures = 0
    for i, pair in enumerate(iter_pairs(task)):
        x = one_hot_30(pair['input'])
        y_expected = one_hot_30(pair['output'])
        y = sess.run(None, {'input': x})[0]
        if not np.array_equal(y, y_expected):
            failures += 1
            print('FAIL pair', i)
            break
    print('OK' if failures == 0 else 'FAILED')

if __name__ == '__main__':
    main()
