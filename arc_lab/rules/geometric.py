from __future__ import annotations
from typing import Callable, Dict, Optional, Tuple
import numpy as np
from arc_lab.io import Task, iter_pairs, Grid
from arc_lab.rules.base import RuleResult, validate_rule


def _np_to_grid(a: np.ndarray) -> Grid:
    return a.astype(int).tolist()


def _shape(g: Grid) -> Tuple[int, int]:
    a = np.asarray(g)
    return int(a.shape[0]), int(a.shape[1])


def _constant_shapes(task: Task) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    in_shape = None
    out_shape = None
    for pair in iter_pairs(task):
        ish = _shape(pair['input'])
        osh = _shape(pair['output'])
        if in_shape is None:
            in_shape, out_shape = ish, osh
        elif ish != in_shape or osh != out_shape:
            return None
    if in_shape is None or out_shape is None:
        return None
    if max(*in_shape, *out_shape) > 30:
        return None
    return in_shape, out_shape


def _matches(task: Task, fn: Callable[[np.ndarray], np.ndarray]) -> bool:
    for pair in iter_pairs(task):
        if not np.array_equal(fn(np.asarray(pair['input'])), np.asarray(pair['output'])):
            return False
    return True


def _make_result(
    task: Task,
    name: str,
    fn: Callable[[np.ndarray], np.ndarray],
    params: Dict[str, int | str],
    reason: str = '',
) -> Optional[RuleResult]:
    res = RuleResult(
        name=name,
        params=params,
        predict=lambda g, fn=fn: _np_to_grid(fn(np.asarray(g))),
        export_kind='spatial',
        reason=reason or str(params.get('reason', '')),
    )
    return res if validate_rule(task, res) else None


def find_simple_geometric(task: Task) -> Optional[RuleResult]:
    """Transformations spatiales exportables en ONNX statique.

    Les dimensions utiles doivent être constantes pour la tâche: le modèle ONNX
    découpe cette zone dans le canevas 30x30, applique la transformation, puis
    remet le résultat en haut à gauche.
    """
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    candidates = [
        ('flip_vertical', lambda a: np.flipud(a), (h, w), {'kind': 'flip_vertical'}),
        ('flip_horizontal', lambda a: np.fliplr(a), (h, w), {'kind': 'flip_horizontal'}),
        ('rot90', lambda a: np.rot90(a, 1), (w, h), {'kind': 'rot90'}),
        ('rot180', lambda a: np.rot90(a, 2), (h, w), {'kind': 'rot180'}),
        ('rot270', lambda a: np.rot90(a, 3), (w, h), {'kind': 'rot270'}),
    ]
    for name, fn, expected_shape, extra in candidates:
        if out_shape == expected_shape and _matches(task, fn):
            reason = f'{name} on fixed input shape {h}x{w}'
            return _make_result(task, name, fn, {'h': h, 'w': w, 'reason': reason, **extra}, reason)
    return None


def find_shift(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    if in_shape != out_shape:
        return None
    h, w = in_shape

    def shift_fn(dy: int, dx: int) -> Callable[[np.ndarray], np.ndarray]:
        def _shift(a: np.ndarray) -> np.ndarray:
            out = np.zeros_like(a)
            src_r0, src_r1 = max(0, -dy), min(h, h - dy)
            src_c0, src_c1 = max(0, -dx), min(w, w - dx)
            dst_r0, dst_c0 = max(0, dy), max(0, dx)
            if src_r1 > src_r0 and src_c1 > src_c0:
                out[dst_r0:dst_r0 + (src_r1 - src_r0), dst_c0:dst_c0 + (src_c1 - src_c0)] = a[src_r0:src_r1, src_c0:src_c1]
            return out
        return _shift

    for dy in range(-h + 1, h):
        for dx in range(-w + 1, w):
            if dy == 0 and dx == 0:
                continue
            fn = shift_fn(dy, dx)
            if _matches(task, fn):
                reason = f'shift fixed {h}x{w} grid by dy={dy}, dx={dx}, fill bg=0'
                return _make_result(task, f'shift_{dy}_{dx}', fn, {'kind': 'shift', 'h': h, 'w': w, 'dy': dy, 'dx': dx, 'reason': reason}, reason)
    return None


def find_fixed_crop(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    oh, ow = out_shape
    if oh > h or ow > w or (oh, ow) == (h, w):
        return None
    for r0 in range(h - oh + 1):
        for c0 in range(w - ow + 1):
            fn = lambda a, r0=r0, c0=c0: a[r0:r0 + oh, c0:c0 + ow]
            if _matches(task, fn):
                reason = f'crop fixed window r={r0}, c={c0}, h={oh}, w={ow}'
                return _make_result(
                    task,
                    f'crop_{r0}_{c0}_{oh}_{ow}',
                    fn,
                    {'kind': 'crop', 'h': h, 'w': w, 'r0': r0, 'c0': c0, 'oh': oh, 'ow': ow, 'reason': reason},
                    reason,
                )
    return None


def find_fixed_pad(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    oh, ow = out_shape
    if oh < h or ow < w or (oh, ow) == (h, w):
        return None

    def pad_fn(r0: int, c0: int, bg: int) -> Callable[[np.ndarray], np.ndarray]:
        def _pad(a: np.ndarray) -> np.ndarray:
            out = np.full((oh, ow), bg, dtype=a.dtype)
            out[r0:r0 + h, c0:c0 + w] = a
            return out
        return _pad

    for r0 in range(oh - h + 1):
        for c0 in range(ow - w + 1):
            for bg in range(10):
                fn = pad_fn(r0, c0, bg)
                if _matches(task, fn):
                    reason = f'pad fixed {h}x{w} input to {oh}x{ow} at r={r0}, c={c0}, bg={bg}'
                    return _make_result(
                        task,
                        f'pad_{r0}_{c0}_{oh}_{ow}_bg{bg}',
                        fn,
                        {'kind': 'pad', 'h': h, 'w': w, 'r0': r0, 'c0': c0, 'oh': oh, 'ow': ow, 'bg': bg, 'reason': reason},
                        reason,
                    )
    return None


def _bbox(a: np.ndarray, bg: int) -> Optional[Tuple[int, int, int, int]]:
    rows, cols = np.where(a != bg)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def find_fixed_object_bbox(task: Task) -> Optional[RuleResult]:
    """Croppe la même boîte englobante d'objet, si elle est constante."""
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    first = next(iter_pairs(task), None)
    if not first:
        return None
    bg = int(np.asarray(first['input'])[0, 0])
    box = _bbox(np.asarray(first['input']), bg)
    if box is None:
        return None
    r0, c0, r1, c1 = box
    if (r1 - r0, c1 - c0) != out_shape:
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        return a[r0:r1, c0:c1]

    for pair in iter_pairs(task):
        a = np.asarray(pair['input'])
        if _bbox(a, bg) != box:
            return None
    if _matches(task, fn):
        reason = f'constant object bbox with bg={bg}: r={r0}, c={c0}, h={r1-r0}, w={c1-c0}'
        return _make_result(
            task,
            f'object_bbox_{r0}_{c0}_{r1-r0}_{c1-c0}',
            fn,
            {'kind': 'crop', 'h': h, 'w': w, 'r0': r0, 'c0': c0, 'oh': r1 - r0, 'ow': c1 - c0, 'reason': reason},
            reason,
        )
    return None
