from __future__ import annotations
from typing import Callable, Dict, Optional, Tuple
import numpy as np
from arc_lab.io import Grid, Task, iter_pairs
from arc_lab.rules.base import RuleResult, validate_rule


def _np_to_grid(a: np.ndarray) -> Grid:
    return a.astype(int).tolist()


def _same_shape(task: Task) -> Optional[Tuple[int, int]]:
    shape = None
    for pair in iter_pairs(task):
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if a.shape != b.shape or max(*a.shape) > 30:
            return None
        if shape is None:
            shape = (int(a.shape[0]), int(a.shape[1]))
        elif shape != a.shape:
            return None
    return shape


def _same_pair_shapes(task: Task) -> Optional[Tuple[int, int]]:
    max_h = 0
    max_w = 0
    seen = False
    for pair in iter_pairs(task):
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if a.shape != b.shape or max(*a.shape) > 30:
            return None
        max_h = max(max_h, int(a.shape[0]))
        max_w = max(max_w, int(a.shape[1]))
        seen = True
    return (max_h, max_w) if seen else None


def _matches(task: Task, fn: Callable[[np.ndarray], np.ndarray]) -> bool:
    for pair in iter_pairs(task):
        if not np.array_equal(fn(np.asarray(pair['input'])), np.asarray(pair['output'])):
            return False
    return True


def _result(task: Task, name: str, params: Dict, fn: Callable[[np.ndarray], np.ndarray], reason: str) -> Optional[RuleResult]:
    res = RuleResult(name=name, params=params, predict=lambda g: _np_to_grid(fn(np.asarray(g))), export_kind='spatial', reason=reason)
    return res if validate_rule(task, res) else None


def _neighbor_count(a: np.ndarray, color: int, include_center: bool = False, diagonal: bool = True) -> np.ndarray:
    h, w = a.shape
    out = np.zeros((h, w), dtype=int)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if not include_center and dr == 0 and dc == 0:
                continue
            if not diagonal and abs(dr) + abs(dc) == 2:
                continue
            src_r0, src_r1 = max(0, -dr), min(h, h - dr)
            src_c0, src_c1 = max(0, -dc), min(w, w - dc)
            dst_r0, dst_c0 = max(0, dr), max(0, dc)
            out[dst_r0:dst_r0 + (src_r1 - src_r0), dst_c0:dst_c0 + (src_c1 - src_c0)] += (a[src_r0:src_r1, src_c0:src_c1] == color)
    return out


def find_adjacent_recolor(task: Task) -> Optional[RuleResult]:
    shape = _same_pair_shapes(task)
    if not shape:
        return None
    h, w = shape
    colors = range(10)
    for src in colors:
        for dst in colors:
            if dst == src:
                continue
            for adj in colors:
                for diagonal in (False, True):
                    max_n = 8 if diagonal else 4
                    for threshold in range(1, max_n + 1):
                        def fn(a: np.ndarray, src=src, dst=dst, adj=adj, diagonal=diagonal, threshold=threshold) -> np.ndarray:
                            out = a.copy()
                            mask = (a == src) & (_neighbor_count(a, adj, diagonal=diagonal) >= threshold)
                            out[mask] = dst
                            return out
                        if _matches(task, fn):
                            mode = '8-neighbor' if diagonal else '4-neighbor'
                            reason = f'replace color {src} by {dst} only when {mode} count of color {adj} is >= {threshold}'
                            return _result(
                                task,
                                'adjacent_recolor',
                                {'kind': 'adjacent_recolor', 'h': h, 'w': w, 'src': src, 'dst': dst, 'adj': adj, 'diagonal': int(diagonal), 'threshold': threshold, 'reason': reason},
                                fn,
                                reason,
                            )
    return None


def find_cross_interior_recolor(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    for src in range(1, 10):
        for dst in range(10):
            if dst == src:
                continue
            def fn(a: np.ndarray, src=src, dst=dst) -> np.ndarray:
                out = a.copy()
                mask = a == src
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    shifted = np.zeros_like(mask)
                    sr0, sr1 = max(0, -dr), min(h, h - dr)
                    sc0, sc1 = max(0, -dc), min(w, w - dc)
                    shifted[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] = a[sr0:sr1, sc0:sc1] == src
                    mask &= shifted
                out[mask] = dst
                return out
            if _matches(task, fn):
                reason = f'recolor color {src} interior cells with four {src} neighbors to {dst}'
                return _result(task, 'cross_interior_recolor', {'kind': 'cross_interior_recolor', 'h': h, 'w': w, 'src': src, 'dst': dst, 'reason': reason}, fn, reason)
    return None


def find_plus_component_recolor(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    for src in range(1, 10):
        for dst in range(10):
            if dst == src:
                continue
            def fn(a: np.ndarray, src=src, dst=dst) -> np.ndarray:
                centers = a == src
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    shifted = np.zeros_like(centers)
                    sr0, sr1 = max(0, -dr), min(h, h - dr)
                    sc0, sc1 = max(0, -dc), min(w, w - dc)
                    shifted[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] = a[sr0:sr1, sc0:sc1] == src
                    centers &= shifted
                mask = np.zeros_like(centers)
                for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                    sr0, sr1 = max(0, -dr), min(h, h - dr)
                    sc0, sc1 = max(0, -dc), min(w, w - dc)
                    mask[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] |= centers[sr0:sr1, sc0:sc1]
                out = a.copy()
                out[mask & (a == src)] = dst
                return out
            if _matches(task, fn):
                reason = f'recolor plus-shaped color {src} components to {dst}'
                return _result(task, 'plus_component_recolor', {'kind': 'plus_component_recolor', 'h': h, 'w': w, 'src': src, 'dst': dst, 'reason': reason}, fn, reason)
    return None


def _apply_marker_pattern(a: np.ndarray, marker: int, pattern: Dict[Tuple[int, int], int]) -> np.ndarray:
    out = a.copy()
    h, w = a.shape
    for r, c in zip(*np.where(a == marker)):
        for (dr, dc), color in pattern.items():
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w:
                out[rr, cc] = color
    return out


def find_marker_stencil(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    for marker in range(1, 10):
        for fill in range(1, 10):
            if fill == marker:
                continue
            halo = {(dr, dc): fill for dr in (-1, 0, 1) for dc in (-1, 0, 1) if not (dr == 0 and dc == 0)}
            def fn_halo(a: np.ndarray, marker=marker, halo=halo) -> np.ndarray:
                return _apply_marker_pattern(a, marker, halo)
            if _matches(task, fn_halo):
                reason = f'overlay 8-neighbor color {fill} halo around markers color {marker}'
                return _result(task, 'marker_halo', {'kind': 'marker_stencil', 'h': h, 'w': w, 'marker': marker, 'pattern': {f'{k[0]},{k[1]}': v for k, v in halo.items()}, 'reason': reason}, fn_halo, reason)

            diamond = {(0, 0): 0, (-1, 0): fill, (1, 0): fill, (0, -1): fill, (0, 1): fill, (-1, -1): marker, (-1, 1): marker, (1, -1): marker, (1, 1): marker}
            def fn_diamond(a: np.ndarray, marker=marker, diamond=diamond) -> np.ndarray:
                return _apply_marker_pattern(a, marker, diamond)
            if _matches(task, fn_diamond):
                reason = f'overlay diamond stencil around markers color {marker}: orthogonal={fill}, diagonal={marker}, center=0'
                return _result(task, 'marker_diamond', {'kind': 'marker_stencil', 'h': h, 'w': w, 'marker': marker, 'pattern': {f'{k[0]},{k[1]}': v for k, v in diamond.items()}, 'reason': reason}, fn_diamond, reason)
    return None


def find_zero_marker_halo(task: Task) -> Optional[RuleResult]:
    shape = _same_pair_shapes(task)
    if not shape:
        return None
    h, w = shape
    for marker in range(1, 10):
        for fill in range(1, 10):
            if fill == marker:
                continue
            for diagonal in (True, False):
                def fn(a: np.ndarray, marker=marker, fill=fill, diagonal=diagonal) -> np.ndarray:
                    out = a.copy()
                    mask = (a == 0) & (_neighbor_count(a, marker, diagonal=diagonal) > 0)
                    out[mask] = fill
                    return out
                if _matches(task, fn):
                    mode = '8-neighbor' if diagonal else '4-neighbor'
                    reason = f'fill zero cells {mode} adjacent to marker color {marker} with {fill}'
                    return _result(
                        task,
                        'zero_marker_halo',
                        {'kind': 'zero_marker_halo', 'h': h, 'w': w, 'marker': marker, 'fill': fill, 'diagonal': int(diagonal), 'reason': reason},
                        fn,
                        reason,
                    )
    return None


def find_hollow_square_to_plus(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    for src in range(1, 10):
        for dst in range(1, 10):
            if dst == src:
                continue
            def fn(a: np.ndarray, src=src, dst=dst) -> np.ndarray:
                ring = a == src
                centers = a == 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        shifted = np.zeros_like(centers)
                        sr0, sr1 = max(0, -dr), min(h, h - dr)
                        sc0, sc1 = max(0, -dc), min(w, w - dc)
                        shifted[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] = ring[sr0:sr1, sc0:sc1]
                        centers &= shifted
                out = a.copy()
                for r, c in zip(*np.where(centers)):
                    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                        out[r + dr, c + dc] = 0
                    for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                        out[r + dr, c + dc] = dst
                return out
            if _matches(task, fn):
                reason = f'convert hollow 3x3 squares of color {src} into pluses of color {dst}'
                return _result(task, 'hollow_square_to_plus', {'kind': 'hollow_square_to_plus', 'h': h, 'w': w, 'src': src, 'dst': dst, 'reason': reason}, fn, reason)
    return None


def find_marker_rectangle_fill(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    if h > 10 or w > 10:
        return None
    for marker in range(1, 10):
        for fill in range(1, 10):
            if fill == marker:
                continue
            def fn(a: np.ndarray, marker=marker, fill=fill) -> np.ndarray:
                out = a.copy()
                rows, cols = np.where(a == marker)
                points = set(zip(rows.tolist(), cols.tolist()))
                for r1 in range(h):
                    for r2 in range(r1 + 2, h):
                        for c1 in range(w):
                            for c2 in range(c1 + 2, w):
                                if (r1, c1) in points and (r1, c2) in points and (r2, c1) in points and (r2, c2) in points:
                                    interior = out[r1 + 1:r2, c1 + 1:c2]
                                    interior[interior == 0] = fill
                return out
            if _matches(task, fn):
                reason = f'fill zero interiors of rectangles whose four corners are marker color {marker} with {fill}'
                res = RuleResult(
                    name='marker_rectangle_fill',
                    params={'kind': 'marker_rectangle_fill', 'h': h, 'w': w, 'marker': marker, 'fill': fill, 'reason': reason},
                    predict=lambda g, fn=fn: _np_to_grid(fn(np.asarray(g))),
                    export_kind='spatial',
                    reason=reason,
                )
                return res if validate_rule(task, res) else None
    return None


def find_blank_border_fill(task: Task) -> Optional[RuleResult]:
    shape = _same_pair_shapes(task)
    if not shape:
        return None
    h, w = shape
    for fill in range(1, 10):
        def fn(a: np.ndarray, fill=fill) -> np.ndarray:
            out = a.copy()
            if np.any(a != 0):
                return out
            if a.shape[0] == 0 or a.shape[1] == 0:
                return out
            out[0, :] = fill
            out[-1, :] = fill
            out[:, 0] = fill
            out[:, -1] = fill
            return out
        if _matches(task, fn):
            reason = f'fill border of all-zero grids with color {fill}'
            return _result(task, 'blank_border_fill', {'kind': 'blank_border_fill', 'h': h, 'w': w, 'fill': fill, 'reason': reason}, fn, reason)
    return None


def find_row_col_intersections(task: Task) -> Optional[RuleResult]:
    shape = _same_shape(task)
    if not shape:
        return None
    h, w = shape
    for marker in range(1, 10):
        for fill in range(1, 10):
            if fill == marker:
                continue
            for row in range(h):
                for col in range(w):
                    def fn(a: np.ndarray, marker=marker, fill=fill, row=row, col=col) -> np.ndarray:
                        out = a.copy()
                        rows = a[:, col] == marker
                        cols = a[row, :] == marker
                        mask = rows[:, None] & cols[None, :] & (a == 0)
                        out[mask] = fill
                        return out
                    if _matches(task, fn):
                        reason = f'fill intersections from marker row {row} and marker column {col}: {marker}->new {fill}'
                        return _result(task, 'row_col_intersections', {'kind': 'row_col_intersections', 'h': h, 'w': w, 'marker': marker, 'fill': fill, 'row': row, 'col': col, 'reason': reason}, fn, reason)
    return None
