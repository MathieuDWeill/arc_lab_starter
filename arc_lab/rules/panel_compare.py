from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from arc_lab.io import Grid, Task, iter_pairs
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


def _split(a: np.ndarray, orientation: str, ph: int, pw: int) -> tuple[np.ndarray, np.ndarray]:
    if orientation == 'vertical':
        return a[:ph, :pw], a[:ph, pw + 1:pw + 1 + pw]
    return a[:ph, :pw], a[ph + 1:ph + 1 + ph, :pw]


def _mask(left: np.ndarray, right: np.ndarray, predicate: str, color_a: int | None = None, color_b: int | None = None) -> np.ndarray:
    if predicate == 'eq':
        return left == right
    if predicate == 'neq':
        return left != right
    if predicate == 'both_zero':
        return (left == 0) & (right == 0)
    if predicate == 'left_zero_right_nonzero':
        return (left == 0) & (right != 0)
    if predicate == 'left_nonzero_right_zero':
        return (left != 0) & (right == 0)
    if predicate == 'both_nonzero':
        return (left != 0) & (right != 0)
    if predicate == 'colors':
        return (left == int(color_a)) & (right == int(color_b))
    raise ValueError(f'unknown panel predicate {predicate}')


def _predict(
    a: np.ndarray,
    orientation: str,
    ph: int,
    pw: int,
    predicate: str,
    active: int,
    bg: int,
    color_a: int | None = None,
    color_b: int | None = None,
) -> np.ndarray:
    left, right = _split(a, orientation, ph, pw)
    out = np.full((ph, pw), bg, dtype=int)
    out[_mask(left, right, predicate, color_a, color_b)] = active
    return out


def find_panel_compare(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    ph, pw = out_shape
    layouts: list[str] = []
    if h == ph and w == 2 * pw + 1:
        layouts.append('vertical')
    if w == pw and h == 2 * ph + 1:
        layouts.append('horizontal')
    if not layouts:
        return None

    pairs = list(iter_pairs(task))
    output_colors = sorted({int(v) for pair in pairs for v in np.unique(np.asarray(pair['output']))})
    bg_candidates = [0]
    for pair in pairs:
        b = np.asarray(pair['output'])
        vals, counts = np.unique(b, return_counts=True)
        bg = int(vals[int(np.argmax(counts))])
        if bg not in bg_candidates:
            bg_candidates.append(bg)

    predicates: list[tuple[str, int | None, int | None]] = [
        ('eq', None, None),
        ('neq', None, None),
        ('both_zero', None, None),
        ('left_zero_right_nonzero', None, None),
        ('left_nonzero_right_zero', None, None),
        ('both_nonzero', None, None),
    ]
    input_colors = sorted({int(v) for pair in pairs for v in np.unique(np.asarray(pair['input']))})
    for color_a in input_colors:
        for color_b in input_colors:
            predicates.append(('colors', color_a, color_b))

    for orientation in layouts:
        divider_index = pw if orientation == 'vertical' else ph
        divider_colors = set()
        for pair in pairs:
            a = np.asarray(pair['input'])
            if orientation == 'vertical':
                divider_colors.update(int(v) for v in np.unique(a[:ph, divider_index]))
            else:
                divider_colors.update(int(v) for v in np.unique(a[divider_index, :pw]))
        for predicate, color_a, color_b in predicates:
            for bg in bg_candidates:
                active_candidates = [c for c in output_colors if c != bg]
                if not active_candidates:
                    continue
                for active in active_candidates:
                    def fn(
                        a: np.ndarray,
                        orientation=orientation,
                        predicate=predicate,
                        color_a=color_a,
                        color_b=color_b,
                        active=active,
                        bg=bg,
                    ) -> np.ndarray:
                        return _predict(a, orientation, ph, pw, predicate, active, bg, color_a, color_b)

                    ok = True
                    for pair in pairs:
                        if not np.array_equal(fn(np.asarray(pair['input'])), np.asarray(pair['output'])):
                            ok = False
                            break
                    if not ok:
                        continue
                    reason = (
                        f'{orientation} panel comparison predicate={predicate} '
                        f'active={active}, bg={bg}, divider_colors={sorted(divider_colors)}'
                    )
                    params = {
                        'kind': 'panel_compare',
                        'h': h,
                        'w': w,
                        'orientation': orientation,
                        'ph': ph,
                        'pw': pw,
                        'predicate': predicate,
                        'active': int(active),
                        'bg': int(bg),
                        'divider_index': int(divider_index),
                        'reason': reason,
                    }
                    if color_a is not None:
                        params['color_a'] = int(color_a)
                    if color_b is not None:
                        params['color_b'] = int(color_b)
                    res = RuleResult(
                        name='panel_compare',
                        params=params,
                        predict=lambda g, fn=fn: _np_to_grid(fn(np.asarray(g))),
                        export_kind='spatial',
                        reason=reason,
                    )
                    return res if validate_rule(task, res) else None
    return None
