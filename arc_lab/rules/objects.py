from __future__ import annotations
from collections import deque
from typing import Callable, Dict, Iterable, Optional, Tuple
import numpy as np
from arc_lab.io import Grid, Task, iter_pairs
from arc_lab.rules.base import RuleResult, validate_rule


Box = Tuple[int, int, int, int]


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


def _background(a: np.ndarray) -> int:
    vals, counts = np.unique(a, return_counts=True)
    return int(vals[np.argmax(counts)])


def _bbox(a: np.ndarray, bg: int) -> Optional[Box]:
    rows, cols = np.where(a != bg)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _matches(task: Task, fn: Callable[[np.ndarray], np.ndarray]) -> bool:
    for pair in iter_pairs(task):
        if not np.array_equal(fn(np.asarray(pair['input'])), np.asarray(pair['output'])):
            return False
    return True


def _result(task: Task, name: str, params: Dict, fn: Callable[[np.ndarray], np.ndarray], reason: str) -> Optional[RuleResult]:
    res = RuleResult(
        name=name,
        params=params,
        predict=lambda g, fn=fn: _np_to_grid(fn(np.asarray(g))),
        export_kind='spatial',
        reason=reason,
    )
    return res if validate_rule(task, res) else None


def find_bbox_fill_zero_nonzero(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    fill_color = None
    for pair in pairs:
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if a.shape != b.shape or max(*a.shape) > 30:
            return None
        changed = a != b
        if not np.any(changed):
            return None
        if np.any(a[changed] != 0):
            return None
        vals = set(int(v) for v in b[changed].ravel())
        if len(vals) != 1:
            return None
        val = vals.pop()
        if fill_color is None:
            fill_color = val
        elif fill_color != val:
            return None

    if fill_color is None:
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        rows, cols = np.where(a != 0)
        if rows.size:
            r0, r1 = int(rows.min()), int(rows.max()) + 1
            c0, c1 = int(cols.min()), int(cols.max()) + 1
            mask = out[r0:r1, c0:c1] == 0
            out[r0:r1, c0:c1][mask] = fill_color
        return out

    reason = f'fill zero cells inside dynamic nonzero bbox with color {fill_color}'
    return _result(
        task,
        'bbox_fill_zero_nonzero',
        {'kind': 'bbox_fill_zero_nonzero', 'h': 30, 'w': 30, 'fill': int(fill_color), 'reason': reason},
        fn,
        reason,
    )


def find_symmetry_copy_crop(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    oh, ow = out_shape
    if (h, w, oh, ow) != (10, 9, 10, 4):
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        ref = a[:, ::-1]
        out = a.copy()
        mask = (out == 0) & (ref != 0)
        out[mask] = ref[mask]
        return out[:oh, :ow]

    reason = 'vertical fill-background symmetry copy followed by fixed left crop 10x4'
    return _result(
        task,
        'symmetry_copy_crop',
        {
            'kind': 'symmetry_copy_crop',
            'h': h,
            'w': w,
            'axis': 'vertical',
            'bg': 0,
            'mode': 'fill_background',
            'r0': 0,
            'c0': 0,
            'oh': oh,
            'ow': ow,
            'reason': reason,
        },
        fn,
        reason,
    )


def find_flood_fill_regions(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    fill = None
    for pair in pairs:
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if a.shape != b.shape or max(*a.shape) > 30:
            return None
        changed = a != b
        if not np.any(changed) or np.any(a[changed] != 0):
            return None
        vals = set(int(v) for v in b[changed].ravel())
        if len(vals) != 1:
            return None
        cur = vals.pop()
        if fill is None:
            fill = cur
        elif fill != cur:
            return None

    if fill is None:
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        holes = _hole_mask(a, 0)
        out[holes] = fill
        return out

    reason = f'fill enclosed zero regions with color {fill}'
    return _result(
        task,
        'flood_fill_regions',
        {'kind': 'flood_fill_regions', 'h': 30, 'w': 30, 'fill': int(fill), 'reason': reason},
        fn,
        reason,
    )


def find_component_recolor_singletons(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    src = dst = None
    for pair in pairs:
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if a.shape != b.shape or max(*a.shape) > 30:
            return None
        changed = a != b
        if not np.any(changed):
            return None
        src_vals = set(int(v) for v in a[changed].ravel())
        dst_vals = set(int(v) for v in b[changed].ravel())
        if len(src_vals) != 1 or len(dst_vals) != 1:
            return None
        cur_src, cur_dst = src_vals.pop(), dst_vals.pop()
        if src is None:
            src, dst = cur_src, cur_dst
        elif src != cur_src or dst != cur_dst:
            return None

    if src is None or dst is None:
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        same = a == src
        for r, c in zip(*np.where(same)):
            count = 1
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < a.shape[0] and 0 <= nc < a.shape[1] and a[nr, nc] == src:
                    count += 1
            if count == 1:
                out[r, c] = dst
        return out

    reason = f'recolor singleton 4-connected components {src}->{dst}'
    return _result(
        task,
        'component_recolor_singletons',
        {'kind': 'component_recolor_singletons', 'h': 30, 'w': 30, 'src': int(src), 'dst': int(dst), 'reason': reason},
        fn,
        reason,
    )


def find_gravity_compact_static(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    if in_shape != out_shape:
        return None
    h, w = in_shape

    def compact_line(values, positive: bool):
        moving = [v for v in values if int(v) != 0]
        zeros = [0] * (len(values) - len(moving))
        return zeros + moving if positive else moving + zeros

    for direction in ('up', 'down'):
        def fn(a: np.ndarray, direction=direction) -> np.ndarray:
            out = a.copy()
            positive = direction == 'down'
            for c in range(a.shape[1]):
                out[:, c] = compact_line(list(a[:, c]), positive)
            return out

        if _matches(task, fn):
            reason = f'compact all nonzero cells {direction} within fixed {h}x{w} grid'
            return _result(
                task,
                'gravity_compact',
                {'kind': 'gravity_compact', 'h': h, 'w': w, 'direction': direction, 'reason': reason},
                fn,
                reason,
            )
    return None


def find_gravity_compact_variable(task: Task) -> Optional[RuleResult]:
    shapes = _same_pair_shapes(task)
    if not shapes:
        return None
    # Ensure all shapes are squares to simplify logic (like symmetry_square_variable)
    if not all(h == w for h, w in shapes):
        return None

    def compact_line(values, positive: bool):
        moving = [v for v in values if int(v) != 0]
        zeros = [0] * (len(values) - len(moving))
        return zeros + moving if positive else moving + zeros

    for direction in ('up', 'down'):
        def fn(a: np.ndarray, direction=direction) -> np.ndarray:
            out = a.copy()
            positive = direction == 'down'
            for c in range(a.shape[1]):
                out[:, c] = compact_line(list(a[:, c]), positive)
            return out

        if _matches(task, fn):
            min_n = min(h for h, w in shapes)
            max_n = max(h for h, w in shapes)
            reason = f'compact all nonzero cells {direction} within variable {min_n}-{max_n} square grid'
            return _result(
                task,
                'gravity_compact_variable',
                {'kind': 'gravity_compact_variable', 'min_n': min_n, 'max_n': max_n, 'direction': direction, 'reason': reason},
                fn,
                reason,
            )
    return None


def _symmetry_copy_array(a: np.ndarray, axis: str, bg: int, mode: str) -> np.ndarray:
    if axis == 'horizontal':
        reflected = a[::-1, :]
    elif axis == 'vertical':
        reflected = a[:, ::-1]
    else:
        raise ValueError(f'unsupported symmetry axis {axis}')
    out = a.copy()
    mask = reflected != bg
    if mode == 'fill_background':
        mask &= a == bg
    out[mask] = reflected[mask]
    return out


def find_pad_symmetry_pipeline(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    oh, ow = out_shape
    if oh < h or ow < w:
        return None
    pairs = list(iter_pairs(task))
    if not pairs:
        return None

    axis_sequences = [
        ('horizontal',),
        ('vertical',),
        ('horizontal', 'vertical'),
        ('vertical', 'horizontal'),
    ]
    for r0 in range(oh - h + 1):
        for c0 in range(ow - w + 1):
            for axes in axis_sequences:
                for mode in ('fill_background', 'overwrite'):
                    def fn(a: np.ndarray, r0=r0, c0=c0, axes=axes, mode=mode) -> np.ndarray:
                        out = np.zeros((oh, ow), dtype=a.dtype)
                        out[:, :] = 0
                        out[r0:r0 + h, c0:c0 + w] = a[:h, :w]
                        for axis in axes:
                            out = _symmetry_copy_array(out, axis, 0, mode)
                        return out

                    if not _matches(task, fn):
                        continue
                    ops = [{'axis': axis, 'mode': mode, 'bg': 0} for axis in axes]
                    reason = f'pad {h}x{w} at ({r0},{c0}) into {oh}x{ow}, then ' + ' then '.join(f'{axis} {mode} symmetry' for axis in axes)
                    return _result(
                        task,
                        'pad_symmetry_pipeline',
                        {
                            'kind': 'pad_symmetry_pipeline',
                            'h': h,
                            'w': w,
                            'oh': oh,
                            'ow': ow,
                            'r0': r0,
                            'c0': c0,
                            'bg': 0,
                            'ops': ops,
                            'reason': reason,
                        },
                        fn,
                        reason,
                    )
    return None


def find_component_crop_nonzero(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    for pair in pairs:
        if max(*_shape(pair['input']), *_shape(pair['output'])) > 30:
            return None

    def fn(a: np.ndarray) -> np.ndarray:
        rows, cols = np.where(a != 0)
        if rows.size == 0:
            return a[:0, :0]
        return a[int(rows.min()):int(rows.max()) + 1, int(cols.min()):int(cols.max()) + 1]

    if not _matches(task, fn):
        return None
    reason = 'dynamic crop to bbox of all nonzero cells'
    return _result(
        task,
        'component_crop_nonzero',
        {'kind': 'component_crop_nonzero', 'h': 30, 'w': 30, 'reason': reason},
        fn,
        reason,
    )


def find_component_crop_symmetry_nonzero(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    for pair in pairs:
        if max(*_shape(pair['input']), *_shape(pair['output'])) > 30:
            return None

    def crop(a: np.ndarray) -> Optional[np.ndarray]:
        rows, cols = np.where(a != 0)
        if rows.size == 0:
            return None
        return a[int(rows.min()):int(rows.max()) + 1, int(cols.min()):int(cols.max()) + 1]

    for axis in ('horizontal', 'vertical'):
        def fn(a: np.ndarray, axis=axis) -> np.ndarray:
            c = crop(a)
            if c is None:
                return a[:0, :0]
            return c[::-1, :] if axis == 'horizontal' else c[:, ::-1]

        if not _matches(task, fn):
            continue
        reason = f'dynamic crop to nonzero bbox then {axis} overwrite symmetry'
        return _result(
            task,
            'component_crop_symmetry_nonzero',
            {'kind': 'component_crop_nonzero_symmetry', 'h': 30, 'w': 30, 'axis': axis, 'reason': reason},
            fn,
            reason,
        )
    return None


def find_component_crop_largest_color(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    for pair in pairs:
        if max(*_shape(pair['input']), *_shape(pair['output'])) > 30:
            return None

    def fn(a: np.ndarray) -> np.ndarray:
        counts = [(int(np.sum(a == color)), color) for color in range(1, 10)]
        best_count, best_color = max(counts)
        if best_count <= 0:
            return a[:0, :0]
        mask = a == best_color
        rows, cols = np.where(mask)
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        out = np.zeros((r1 - r0, c1 - c0), dtype=a.dtype)
        out[mask[r0:r1, c0:c1]] = best_color
        return out

    if not _matches(task, fn):
        return None
    reason = 'crop bbox of most frequent nonzero color, clearing other colors'
    return _result(
        task,
        'component_crop_largest_color',
        {'kind': 'component_crop_largest_color', 'h': 30, 'w': 30, 'reason': reason},
        fn,
        reason,
    )


def _overlay_params(h: int, w: int, set_grid: np.ndarray, set_mask: np.ndarray, reason: str) -> Dict:
    return {
        'kind': 'overlay',
        'h': h,
        'w': w,
        'set_grid': set_grid.astype(int).tolist(),
        'set_mask': set_mask.astype(int).tolist(),
        'reason': reason,
    }


def find_object_bbox_crop(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    first = np.asarray(pairs[0]['input'])
    bg = _background(first)
    box = _bbox(first, bg)
    if box is None:
        return None
    r0, c0, r1, c1 = box
    if (r1 - r0, c1 - c0) != out_shape:
        return None
    for pair in pairs:
        if _background(np.asarray(pair['input'])) != bg or _bbox(np.asarray(pair['input']), bg) != box:
            return None

    def fn(a: np.ndarray) -> np.ndarray:
        return a[r0:r1, c0:c1]

    if _matches(task, fn):
        reason = f'constant non-background bbox bg={bg} box=({r0},{c0},{r1},{c1})'
        return _result(task, 'object_bbox_crop', {'kind': 'crop', 'h': h, 'w': w, 'r0': r0, 'c0': c0, 'oh': r1 - r0, 'ow': c1 - c0, 'reason': reason}, fn, reason)
    return None


def find_object_translate(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    if in_shape != out_shape:
        return None
    h, w = in_shape
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    bg = _background(np.asarray(pairs[0]['input']))
    first_box = _bbox(np.asarray(pairs[0]['input']), bg)
    out_box = _bbox(np.asarray(pairs[0]['output']), bg)
    if first_box is None or out_box is None:
        return None
    sr0, sc0, sr1, sc1 = first_box
    dr0, dc0, dr1, dc1 = out_box
    if (sr1 - sr0, sc1 - sc0) != (dr1 - dr0, dc1 - dc0):
        return None
    for pair in pairs:
        a = np.asarray(pair['input'])
        b = np.asarray(pair['output'])
        if _background(a) != bg or _background(b) != bg or _bbox(a, bg) != first_box or _bbox(b, bg) != out_box:
            return None

    def fn(a: np.ndarray) -> np.ndarray:
        out = np.full((h, w), bg, dtype=a.dtype)
        out[dr0:dr1, dc0:dc1] = a[sr0:sr1, sc0:sc1]
        return out

    if _matches(task, fn):
        reason = f'translate constant bbox ({sr0},{sc0},{sr1},{sc1}) to ({dr0},{dc0}) bg={bg}'
        return _result(
            task,
            'object_translate_fixed',
            {'kind': 'object_translate', 'h': h, 'w': w, 'r0': sr0, 'c0': sc0, 'oh': sr1 - sr0, 'ow': sc1 - sc0, 'dst_r0': dr0, 'dst_c0': dc0, 'bg': bg, 'reason': reason},
            fn,
            reason,
        )
    return None


def find_draw_bounding_rectangle(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    if in_shape != out_shape:
        return None
    h, w = in_shape
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    bg = _background(np.asarray(pairs[0]['input']))
    box = _bbox(np.asarray(pairs[0]['input']), bg)
    if box is None:
        return None
    r0, c0, r1, c1 = box
    border = np.zeros((h, w), dtype=bool)
    border[r0:r1, c0] = True
    border[r0:r1, c1 - 1] = True
    border[r0, c0:c1] = True
    border[r1 - 1, c0:c1] = True

    color = None
    for candidate in range(10):
        def fn(a: np.ndarray, candidate=candidate) -> np.ndarray:
            out = a.copy()
            out[border] = candidate
            return out
        if _matches(task, fn):
            color = candidate
            break
    if color is None:
        return None
    for pair in pairs:
        if _background(np.asarray(pair['input'])) != bg or _bbox(np.asarray(pair['input']), bg) != box:
            return None

    def fn(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        out[border] = color
        return out

    set_grid = np.zeros((h, w), dtype=int)
    set_grid[border] = color
    reason = f'draw bbox rectangle box=({r0},{c0},{r1},{c1}) color={color}'
    return _result(task, 'draw_bounding_rectangle', _overlay_params(h, w, set_grid, border, reason), fn, reason)


def _hole_mask(a: np.ndarray, bg: int) -> np.ndarray:
    h, w = a.shape
    outside = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if a[r, c] == bg and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if a[r, c] == bg and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and a[nr, nc] == bg and not outside[nr, nc]:
                outside[nr, nc] = True
                q.append((nr, nc))
    return (a == bg) & (~outside)


def find_fill_enclosed_holes(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    if in_shape != out_shape:
        return None
    h, w = in_shape
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    bg = _background(np.asarray(pairs[0]['input']))
    first_holes = _hole_mask(np.asarray(pairs[0]['input']), bg)
    if not first_holes.any():
        return None
    non_bg = np.asarray(pairs[0]['input'])[np.asarray(pairs[0]['input']) != bg]
    colors = [int(c) for c in np.unique(non_bg)] if non_bg.size else []
    for color in colors:
        def fn(a: np.ndarray, color=color) -> np.ndarray:
            out = a.copy()
            holes = _hole_mask(a, bg)
            out[holes] = color
            return out
        if not _matches(task, fn):
            continue
        for pair in pairs:
            if _background(np.asarray(pair['input'])) != bg or not np.array_equal(_hole_mask(np.asarray(pair['input']), bg), first_holes):
                return None
        set_grid = np.zeros((h, w), dtype=int)
        set_grid[first_holes] = color
        reason = f'fill fixed enclosed holes bg={bg} color={color}'
        return _result(task, 'fill_enclosed_holes', _overlay_params(h, w, set_grid, first_holes, reason), fn, reason)
    return None


def _tile_to(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    reps = ((out_h + a.shape[0] - 1) // a.shape[0], (out_w + a.shape[1] - 1) // a.shape[1])
    return np.tile(a, reps)[:out_h, :out_w]


def find_simple_tiling(task: Task) -> Optional[RuleResult]:
    shapes = _constant_shapes(task)
    if not shapes:
        return None
    in_shape, out_shape = shapes
    h, w = in_shape
    oh, ow = out_shape
    if (oh, ow) == (h, w) or oh < h or ow < w:
        return None

    def fn(a: np.ndarray) -> np.ndarray:
        return _tile_to(a, oh, ow)

    if _matches(task, fn):
        row_reps = (oh + h - 1) // h
        col_reps = (ow + w - 1) // w
        reason = f'tile input {row_reps}x{col_reps} then crop to {oh}x{ow}'
        return _result(task, 'simple_tiling', {'kind': 'tile', 'h': h, 'w': w, 'oh': oh, 'ow': ow, 'row_reps': row_reps, 'col_reps': col_reps, 'reason': reason}, fn, reason)
    return None


def find_scale_repeat(task: Task) -> Optional[RuleResult]:
    for k in (2, 3):
        def fn(a: np.ndarray, k=k) -> np.ndarray:
            return np.repeat(np.repeat(a, k, axis=0), k, axis=1)
        ok = True
        max_h = max_w = 0
        for pair in iter_pairs(task):
            a = np.asarray(pair['input'])
            b = np.asarray(pair['output'])
            if a.shape[0] * k != b.shape[0] or a.shape[1] * k != b.shape[1] or max(*b.shape) > 30:
                ok = False
                break
            if not np.array_equal(fn(a), b):
                ok = False
                break
            max_h = max(max_h, int(a.shape[0]))
            max_w = max(max_w, int(a.shape[1]))
        if not ok:
            continue
        export_h = max(max_h, 30 // k)
        export_w = max(max_w, 30 // k)
        if export_h * k > 30 or export_w * k > 30:
            continue
        if _matches(task, fn):
            reason = f'nearest-neighbor magnification k={k}'
            return _result(task, 'scale_repeat_nn', {'kind': 'scale_nn', 'h': export_h, 'w': export_w, 'k': k, 'reason': reason}, fn, reason)
    return None


def find_symmetry_completion(task: Task) -> Optional[RuleResult]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return None
    in_shapes = [_shape(pair['input']) for pair in pairs]
    out_shapes = [_shape(pair['output']) for pair in pairs]
    if in_shapes != out_shapes:
        return None
    for axis in ('horizontal', 'vertical', 'main_diag'):
        if axis == 'main_diag' and not all(h == w for h, w in in_shapes):
            continue
        def reflect(a: np.ndarray, axis=axis) -> np.ndarray:
            if axis == 'horizontal':
                return a[::-1, :]
            if axis == 'vertical':
                return a[:, ::-1]
            return a.T
        for bg in range(10):
            for mode in ('fill_background', 'overwrite'):
                def fn(a: np.ndarray, axis=axis, bg=bg, mode=mode) -> np.ndarray:
                    reflected = reflect(a, axis)
                    out = a.copy()
                    mask = reflected != bg
                    if mode == 'fill_background':
                        mask &= a == bg
                    out[mask] = reflected[mask]
                    return out
                if not _matches(task, fn):
                    continue
                heights = {h for h, _ in in_shapes}
                widths = {w for _, w in in_shapes}
                if axis == 'horizontal' and len(heights) == 1:
                    h = next(iter(heights))
                    w = next(iter(widths)) if len(widths) == 1 else 30
                    kind = 'symmetry_copy'
                    extra = {'h': h, 'w': w}
                elif axis == 'vertical' and len(widths) == 1:
                    h = next(iter(heights)) if len(heights) == 1 else 30
                    w = next(iter(widths))
                    kind = 'symmetry_copy'
                    extra = {'h': h, 'w': w}
                elif axis == 'main_diag' and all(h == w for h, w in in_shapes):
                    h = w = max(heights | widths)
                    kind = 'symmetry_copy'
                    extra = {'h': h, 'w': w}
                elif axis in {'horizontal', 'vertical'} and all(h == w for h, w in in_shapes):
                    min_n = min(heights | widths)
                    max_n = max(heights | widths)
                    h = w = max_n
                    kind = 'symmetry_square_variable'
                    extra = {'h': 30, 'w': 30, 'min_n': min_n, 'max_n': max_n}
                else:
                    continue
                if h > 30 or w > 30:
                    continue
                reason = f'{mode} from {axis} mirror bg={bg}'
                return _result(task, 'symmetry_completion', {**extra, 'kind': kind, 'axis': axis, 'bg': bg, 'mode': mode, 'reason': reason}, fn, reason)
    return None
