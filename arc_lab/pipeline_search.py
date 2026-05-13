from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from arc_lab.auto_search import (
    GENERATOR_FUNCS,
    _gen_bbox_fill,
    _gen_component_diagnostics,
    _gen_crop_pad,
    _gen_flood_fill_regions,
    _gen_gravity,
    _gen_line_diagnostics,
    _gen_local_recolor,
    _gen_object_copy_paste,
    _gen_object_sorting,
    _gen_pattern3x3,
    _gen_scale_repeat,
    _gen_symmetry_completion,
    _read_report_solved,
)
from arc_lab.io import iter_pairs, list_task_files, load_task
from arc_lab.rules import FINDERS
from arc_lab.rules.base import RuleResult


FIELDNAMES = [
    'task_id', 'solved', 'pipeline', 'params', 'depth', 'estimated_cost',
    'likely_onnx_exportable', 'family', 'reason',
]
SAFE_EXPORT_KINDS = {'conv1x1_recolor', 'spatial'}
DEFAULT_EXACT_GENERATOR_BUDGET = 1200


@dataclass(frozen=True)
class Primitive:
    name: str
    params: dict
    fn: Callable[[np.ndarray], np.ndarray]
    reason: str
    exportable: bool = False
    family: str = 'generic'


@dataclass
class State:
    grids: tuple[np.ndarray, ...]
    pipeline: tuple[Primitive, ...]
    score: int


def _grid_key(grids: Iterable[np.ndarray]) -> tuple:
    return tuple((tuple(g.shape), tuple(g.astype(int).ravel().tolist())) for g in grids)


def _shape_score(a: np.ndarray, b: np.ndarray) -> int:
    if a.shape != b.shape:
        return 250 + abs(a.shape[0] - b.shape[0]) * 40 + abs(a.shape[1] - b.shape[1]) * 40 + abs(a.size - b.size)
    diff = int(np.count_nonzero(a != b))
    changed_bonus = 0
    if diff:
        same_colors = len(set(a.ravel().tolist()) & set(b.ravel().tolist()))
        changed_bonus = max(0, 10 - same_colors)
    return diff + changed_bonus


def _score(grids: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> int:
    return sum(_shape_score(a, b) for a, b in zip(grids, targets))


def _apply_pipeline(grid: np.ndarray, pipeline: tuple[Primitive, ...]) -> np.ndarray:
    out = grid
    for prim in pipeline:
        out = prim.fn(out)
    return out


def _validate_pipeline(task: dict, pipeline: tuple[Primitive, ...]) -> bool:
    for pair in iter_pairs(task):
        pred = _apply_pipeline(np.asarray(pair['input'], dtype=int), pipeline)
        if not np.array_equal(pred, np.asarray(pair['output'], dtype=int)):
            return False
    return True


def _synthetic_task(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> dict:
    return {
        'train': [
            {'input': a.astype(int).tolist(), 'output': b.astype(int).tolist()}
            for a, b in zip(inputs, targets)
        ]
    }


def _primitive_from_rule(rule: RuleResult, family: str = 'rule') -> Primitive:
    return Primitive(
        name=rule.name,
        params=rule.params,
        fn=lambda a, rule=rule: np.asarray(rule.predict(a.astype(int).tolist()), dtype=int),
        reason=rule.reason,
        exportable=rule.export_kind in SAFE_EXPORT_KINDS,
        family=family,
    )


def _match_train(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...], fn) -> bool:
    try:
        return all(np.array_equal(fn(a), b) for a, b in zip(inputs, targets))
    except Exception:
        return False


def _background(a: np.ndarray) -> int:
    vals, counts = np.unique(a, return_counts=True)
    return int(vals[np.argmax(counts)])


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    rows, cols = np.where(mask)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _components(a: np.ndarray, color: int | None = None, nonzero: bool = False) -> list[list[tuple[int, int]]]:
    if color is None and not nonzero:
        nonzero = True
    mask = a != 0 if nonzero else a == color
    seen = np.zeros(a.shape, dtype=bool)
    comps = []
    for r, c in zip(*np.where(mask)):
        if seen[r, c]:
            continue
        q = deque([(int(r), int(c))])
        seen[r, c] = True
        comp = []
        while q:
            rr, cc = q.popleft()
            comp.append((rr, cc))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < a.shape[0] and 0 <= nc < a.shape[1] and mask[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    q.append((nr, nc))
        comps.append(comp)
    return comps


def _component_patch(a: np.ndarray, comp: list[tuple[int, int]]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    rows = [r for r, _ in comp]
    cols = [c for _, c in comp]
    r0, c0, r1, c1 = min(rows), min(cols), max(rows) + 1, max(cols) + 1
    patch = np.zeros((r1 - r0, c1 - c0), dtype=int)
    for r, c in comp:
        patch[r - r0, c - c0] = a[r, c]
    return patch, (r0, c0, r1, c1)


def _hole_mask(a: np.ndarray, bg: int = 0) -> np.ndarray:
    h, w = a.shape
    outside = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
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


def _fit_global_recolor(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> Primitive | None:
    cmap: dict[int, int] = {}
    for a, b in zip(inputs, targets):
        if a.shape != b.shape:
            return None
        for src, dst in zip(a.ravel(), b.ravel()):
            src_i, dst_i = int(src), int(dst)
            if src_i in cmap and cmap[src_i] != dst_i:
                return None
            cmap[src_i] = dst_i
    full = {i: cmap.get(i, i) for i in range(10)}
    if all(full[i] == i for i in range(10)):
        return None
    return Primitive(
        'recolor',
        {'color_map': full},
        lambda a, full=full: np.vectorize(lambda v: full.get(int(v), int(v)))(a).astype(int),
        'consistent recolor map fitted to current beam state',
        exportable=False,
        family='recolor',
    )


def _spatial_primitives(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> list[Primitive]:
    prims: list[Primitive] = []
    shapes = {g.shape for g in inputs}
    if len(shapes) == 1:
        prims.extend([
            Primitive('flip_horizontal', {}, lambda a: np.fliplr(a), 'horizontal flip', family='flip_rotate', exportable=True),
            Primitive('flip_vertical', {}, lambda a: np.flipud(a), 'vertical flip', family='flip_rotate', exportable=True),
            Primitive('rot90', {}, lambda a: np.rot90(a, 1), 'rotate 90', family='flip_rotate', exportable=True),
            Primitive('rot180', {}, lambda a: np.rot90(a, 2), 'rotate 180', family='flip_rotate', exportable=True),
            Primitive('rot270', {}, lambda a: np.rot90(a, 3), 'rotate 270', family='flip_rotate', exportable=True),
        ])
    for k in (2, 3):
        if all((a.shape[0] * k, a.shape[1] * k) == b.shape and max(*b.shape) <= 30 for a, b in zip(inputs, targets)):
            prims.append(Primitive('scale_repeat', {'k': k}, lambda a, k=k: np.repeat(np.repeat(a, k, axis=0), k, axis=1), f'{k}x nearest scale', True, 'scale_repeat'))
    in_shapes = {a.shape for a in inputs}
    out_shapes = {b.shape for b in targets}
    if len(in_shapes) == 1 and len(out_shapes) == 1:
        h, w = next(iter(in_shapes))
        oh, ow = next(iter(out_shapes))
        if oh <= h and ow <= w:
            for r0 in range(h - oh + 1):
                for c0 in range(w - ow + 1):
                    prims.append(Primitive('crop', {'r0': r0, 'c0': c0, 'h': oh, 'w': ow}, lambda a, r0=r0, c0=c0, oh=oh, ow=ow: a[r0:r0 + oh, c0:c0 + ow], 'fixed crop', True, 'crop'))
        if oh >= h and ow >= w and oh <= 30 and ow <= 30:
            for r0 in range(oh - h + 1):
                for c0 in range(ow - w + 1):
                    def pad(a, r0=r0, c0=c0, oh=oh, ow=ow):
                        out = np.zeros((oh, ow), dtype=int)
                        out[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
                        return out
                    prims.append(Primitive('pad', {'r0': r0, 'c0': c0, 'h': h, 'w': w, 'oh': oh, 'ow': ow}, pad, 'zero pad', True, 'crop_pad'))
    return prims


def _symmetry_primitives() -> list[Primitive]:
    prims = []
    for axis in ('horizontal', 'vertical', 'main_diag', 'anti_diag'):
        for mode in ('fill_background', 'overwrite'):
            def sym(a, axis=axis, mode=mode):
                if axis == 'horizontal':
                    ref = a[::-1, :]
                elif axis == 'vertical':
                    ref = a[:, ::-1]
                elif axis == 'main_diag':
                    if a.shape[0] != a.shape[1]:
                        return a.copy()
                    ref = a.T
                else:
                    if a.shape[0] != a.shape[1]:
                        return a.copy()
                    ref = np.fliplr(np.flipud(a)).T
                out = a.copy()
                mask = ref != 0
                if mode == 'fill_background':
                    mask &= out == 0
                out[mask] = ref[mask]
                return out
            prims.append(Primitive('symmetry_copy', {'axis': axis, 'mode': mode}, sym, f'{mode} {axis}', axis != 'anti_diag', 'symmetry'))
    return prims


def _object_primitives(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> list[Primitive]:
    prims: list[Primitive] = []
    colors = sorted({int(v) for a in inputs for v in np.unique(a) if int(v) != 0})
    target_shapes = {b.shape for b in targets}
    selectors: list[tuple[str, dict, Callable[[np.ndarray], list[tuple[int, int]] | None]]] = []
    for color in [None, *colors[:4]]:
        for rank_name, key_fn in (
            ('largest', lambda comps: sorted(comps, key=len, reverse=True)),
            ('smallest', lambda comps: sorted(comps, key=len)),
        ):
            def select(a, color=color, key_fn=key_fn):
                comps = _components(a, color=color, nonzero=color is None)
                comps = key_fn(comps)
                return comps[0] if comps else None
            selectors.append((f'{rank_name}_component', {'color': color}, select))

    for name, params, select in selectors:
        def crop_obj(a, select=select):
            comp = select(a)
            if not comp:
                return a.copy()
            patch, _ = _component_patch(a, comp)
            return patch
        prims.append(Primitive('crop_object_bbox', {'selector': name, **params}, crop_obj, 'crop selected component bbox', False, 'component_crop'))

        anchors = ('top_left', 'top_right', 'bottom_left', 'bottom_right', 'center')
        if len(target_shapes) == 1 and next(iter(target_shapes)) != inputs[0].shape:
            anchors = ('top_left',)
        for anchor in anchors:
            def paste_anchor(a, select=select, anchor=anchor):
                comp = select(a)
                if not comp:
                    return a.copy()
                patch, _ = _component_patch(a, comp)
                out = np.zeros_like(a)
                ph, pw = patch.shape
                if anchor == 'top_left':
                    r0, c0 = 0, 0
                elif anchor == 'top_right':
                    r0, c0 = 0, a.shape[1] - pw
                elif anchor == 'bottom_left':
                    r0, c0 = a.shape[0] - ph, 0
                elif anchor == 'bottom_right':
                    r0, c0 = a.shape[0] - ph, a.shape[1] - pw
                else:
                    r0, c0 = (a.shape[0] - ph) // 2, (a.shape[1] - pw) // 2
                if r0 < 0 or c0 < 0:
                    return out
                out[r0:r0 + ph, c0:c0 + pw] = patch
                return out
            prims.append(Primitive('paste_object', {'selector': name, **params, 'anchor': anchor}, paste_anchor, 'paste selected component at anchor', False, 'paste_object'))

        deltas = set()
        for a, b in zip(inputs, targets):
            comp = select(a)
            if not comp or a.shape != b.shape:
                continue
            box_a = _bbox_from_mask(a != 0)
            box_b = _bbox_from_mask(b != 0)
            if box_a and box_b:
                deltas.add((box_b[0] - box_a[0], box_b[1] - box_a[1]))
            patch, box = _component_patch(a, comp)
            vals = [a[r, c] for r, c in comp]
            for rr in range(max(0, box[0] - 6), min(a.shape[0] - patch.shape[0] + 1, box[0] + 7)):
                for cc in range(max(0, box[1] - 6), min(a.shape[1] - patch.shape[1] + 1, box[1] + 7)):
                    if np.count_nonzero(b[rr:rr + patch.shape[0], cc:cc + patch.shape[1]]) >= max(1, len(vals) // 2):
                        deltas.add((rr - box[0], cc - box[1]))
        for dy, dx in sorted(deltas):
            if dy == 0 and dx == 0:
                continue
            if abs(dy) > 12 or abs(dx) > 12:
                continue
            def translate(a, select=select, dy=dy, dx=dx):
                out = np.zeros_like(a)
                comp = select(a)
                if not comp:
                    return out
                for r, c in comp:
                    rr, cc = r + dy, c + dx
                    if 0 <= rr < a.shape[0] and 0 <= cc < a.shape[1]:
                        out[rr, cc] = a[r, c]
                return out
            prims.append(Primitive('translate_object', {'selector': name, **params, 'dy': dy, 'dx': dx}, translate, 'translate selected component', False, 'translate_object'))

    return prims


def _same_size_primitives(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> list[Primitive]:
    prims: list[Primitive] = []
    input_colors = sorted({int(v) for a in inputs for v in np.unique(a)})
    target_colors = sorted({int(v) for b in targets for v in np.unique(b)})
    fill_colors = [c for c in target_colors if c != 0] or list(range(1, 10))
    colors = input_colors
    for keep in colors:
        prims.append(Primitive('keep_color', {'color': keep}, lambda a, keep=keep: np.where(a == keep, a, 0), 'keep one color', False, 'color_filter'))
        prims.append(Primitive('remove_color', {'color': keep}, lambda a, keep=keep: np.where(a == keep, 0, a), 'remove one color', False, 'color_filter'))
    for fill in fill_colors:
        def fill_holes(a, fill=fill):
            out = a.copy()
            out[_hole_mask(a, 0)] = fill
            return out
        prims.append(Primitive('fill_holes', {'fill': fill}, fill_holes, 'fill enclosed zero holes', False, 'fill_holes'))

    for color in [None, *[c for c in input_colors if c != 0]]:
        for fill in fill_colors:
            for target in ('border', 'inside_zero'):
                def draw_bbox(a, color=color, fill=fill, target=target):
                    out = a.copy()
                    mask = a != 0 if color is None else a == color
                    box = _bbox_from_mask(mask)
                    if not box:
                        return out
                    r0, c0, r1, c1 = box
                    if target == 'border':
                        out[r0:r1, c0] = fill
                        out[r0:r1, c1 - 1] = fill
                        out[r0, c0:c1] = fill
                        out[r1 - 1, c0:c1] = fill
                    else:
                        z = out[r0:r1, c0:c1] == 0
                        out[r0:r1, c0:c1][z] = fill
                    return out
                prims.append(Primitive('draw_bbox' if target == 'border' else 'bbox_fill_zero', {'color': color, 'fill': fill, 'target': target}, draw_bbox, 'bbox draw/fill', False, 'bbox'))
    return prims


def _line_primitives() -> list[Primitive]:
    return _line_primitives_for_colors(range(1, 10), range(1, 10))


def _line_primitives_for_colors(markers: Iterable[int], fills: Iterable[int]) -> list[Primitive]:
    prims = []
    for marker in markers:
        for fill in fills:
            for mode in ('between', 'extend'):
                def line(a, marker=marker, fill=fill, mode=mode):
                    out = a.copy()
                    pts = [(int(r), int(c)) for r, c in zip(*np.where(a == marker))]
                    for i, (r0, c0) in enumerate(pts):
                        for r1, c1 in pts[i + 1:]:
                            dr, dc = r1 - r0, c1 - c0
                            if not (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
                                continue
                            sr = 0 if dr == 0 else dr // abs(dr)
                            sc = 0 if dc == 0 else dc // abs(dc)
                            start_r, start_c = r0, c0
                            if mode == 'extend':
                                while 0 <= start_r - sr < a.shape[0] and 0 <= start_c - sc < a.shape[1]:
                                    start_r -= sr; start_c -= sc
                                rr, cc = start_r, start_c
                                while 0 <= rr < a.shape[0] and 0 <= cc < a.shape[1]:
                                    if out[rr, cc] == 0:
                                        out[rr, cc] = fill
                                    rr += sr; cc += sc
                            else:
                                n = max(abs(dr), abs(dc))
                                for k in range(1, n):
                                    rr, cc = r0 + sr * k, c0 + sc * k
                                    if out[rr, cc] == 0:
                                        out[rr, cc] = fill
                    return out
                prims.append(Primitive('line_draw_extend', {'marker': marker, 'fill': fill, 'mode': mode}, line, 'draw/extend lines between markers', False, 'line'))
    return prims


def _gravity_primitives() -> list[Primitive]:
    prims = []
    def compact_line(vals, positive: bool, color: int | None):
        arr = list(vals)
        if color is None:
            moving = [v for v in arr if v != 0]
            zeros = [0] * (len(arr) - len(moving))
            return zeros + moving if positive else moving + zeros
        count = sum(1 for v in arr if v == color)
        base = [0 if v == color else v for v in arr]
        slots = [i for i, v in enumerate(base) if v == 0]
        for _ in range(count):
            if not slots:
                break
            base[slots.pop(-1 if positive else 0)] = color
        return base
    for direction in ('down', 'up', 'left', 'right'):
        for color in [None, *range(1, 10)]:
            def gravity(a, direction=direction, color=color):
                out = a.copy()
                if direction in {'down', 'up'}:
                    pos = direction == 'down'
                    for c in range(a.shape[1]):
                        out[:, c] = compact_line(a[:, c], pos, color)
                else:
                    pos = direction == 'right'
                    for r in range(a.shape[0]):
                        out[r, :] = compact_line(a[r, :], pos, color)
                return out
            prims.append(Primitive('gravity_compact', {'direction': direction, 'color': color}, gravity, 'gravity compact', False, 'gravity'))
    return prims


def _count_pattern_primitives(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...]) -> list[Primitive]:
    prims = []
    out_shapes = {b.shape for b in targets}
    if len(out_shapes) != 1:
        return prims
    oh, ow = next(iter(out_shapes))
    if oh > 30 or ow > 30:
        return prims
    if next(iter(out_shapes)) == inputs[0].shape:
        return prims
    input_colors = sorted({int(v) for a in inputs for v in np.unique(a) if int(v) != 0})
    target_colors = sorted({int(v) for b in targets for v in np.unique(b) if int(v) != 0})
    for color in input_colors:
        for orientation in ('row', 'col', 'square'):
            for fill in target_colors or input_colors:
                def count_pattern(a, color=color, orientation=orientation, fill=fill):
                    n = int(np.count_nonzero(a == color))
                    out = np.zeros((oh, ow), dtype=int)
                    if orientation == 'row':
                        out.flat[:min(n, out.size)] = fill
                    elif orientation == 'col':
                        coords = [(r, c) for c in range(ow) for r in range(oh)]
                        for r, c in coords[:min(n, out.size)]:
                            out[r, c] = fill
                    else:
                        side = min(oh, ow, int(np.ceil(np.sqrt(n))))
                        out[:side, :side] = fill
                    return out
                prims.append(Primitive('count_objects_to_pattern', {'color': color, 'orientation': orientation, 'fill': fill, 'oh': oh, 'ow': ow}, count_pattern, 'count color cells to simple pattern', False, 'count_pattern'))
    return prims


def _auto_rule_primitives(inputs: tuple[np.ndarray, ...], targets: tuple[np.ndarray, ...], generator_budget: int) -> list[Primitive]:
    task = _synthetic_task(inputs, targets)
    prims: list[Primitive] = []
    for finder in FINDERS:
        try:
            rule = finder(task)
        except Exception:
            continue
        if rule:
            prims.append(_primitive_from_rule(rule, 'existing_rule'))

    generators = (
        ('local_recolor', _gen_local_recolor),
        ('pattern3x3', _gen_pattern3x3),
        ('crop_pad', _gen_crop_pad),
        ('bbox_fill', _gen_bbox_fill),
        ('line', _gen_line_diagnostics),
        ('component', _gen_component_diagnostics),
        ('symmetry', _gen_symmetry_completion),
        ('copy_paste', _gen_object_copy_paste),
        ('gravity', _gen_gravity),
        ('flood_fill', _gen_flood_fill_regions),
        ('scale_repeat', _gen_scale_repeat),
        ('object_sorting', _gen_object_sorting),
    )
    for family, gen in generators:
        attempts = 0
        try:
            for candidate in gen(task):
                attempts += 1
                if candidate is not None:
                    prims.append(_primitive_from_rule(candidate, family))
                if attempts >= generator_budget:
                    break
        except Exception:
            continue
    return prims


def _candidate_primitives(
    inputs: tuple[np.ndarray, ...],
    targets: tuple[np.ndarray, ...],
    generator_budget: int,
    include_expensive: bool,
) -> list[Primitive]:
    prims = []
    prims.extend(_spatial_primitives(inputs, targets))
    prims.extend(_symmetry_primitives())
    prims.extend(_same_size_primitives(inputs, targets))
    input_colors = sorted({int(v) for a in inputs for v in np.unique(a) if int(v) != 0})
    target_colors = sorted({int(v) for b in targets for v in np.unique(b) if int(v) != 0})
    prims.extend(_line_primitives_for_colors(input_colors, target_colors or input_colors))
    prims.extend(_gravity_primitives())
    prims.extend(_count_pattern_primitives(inputs, targets))
    if include_expensive:
        prims.extend(_object_primitives(inputs, targets))
        prims.extend(_auto_rule_primitives(inputs, targets, generator_budget))
    recolor = _fit_global_recolor(inputs, targets)
    if recolor:
        prims.append(recolor)

    seen = set()
    unique = []
    for prim in prims:
        key = (prim.name, json.dumps(prim.params, sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            unique.append(prim)
    return unique


def search_task(
    task: dict,
    max_depth: int,
    beam_size: int,
    generator_budget: int,
    expensive_depth: int,
) -> tuple[tuple[Primitive, ...] | None, int, str, Counter]:
    train = list(iter_pairs(task, ('train',)))
    if not train:
        return None, 0, 'no train pairs', Counter()
    inputs = tuple(np.asarray(pair['input'], dtype=int) for pair in train)
    targets = tuple(np.asarray(pair['output'], dtype=int) for pair in train)
    direct_counts = Counter()
    for prim in _auto_rule_primitives(inputs, targets, generator_budget):
        direct_counts[prim.name] += 1
        try:
            grids = tuple(prim.fn(g) for g in inputs)
        except Exception:
            continue
        if all(np.array_equal(g, t) for g, t in zip(grids, targets)) and _validate_pipeline(task, (prim,)):
            return (prim,), 1, 'validated train+test+arc-gen in Python via direct primitive', direct_counts
    for prim in (
        _spatial_primitives(inputs, targets)
        + _symmetry_primitives()
        + _same_size_primitives(inputs, targets)
        + _gravity_primitives()
        + _count_pattern_primitives(inputs, targets)
    ):
        direct_counts[prim.name] += 1
        try:
            grids = tuple(prim.fn(g) for g in inputs)
        except Exception:
            continue
        if all(np.array_equal(g, t) for g, t in zip(grids, targets)) and _validate_pipeline(task, (prim,)):
            return (prim,), 1, 'validated train+test+arc-gen in Python via direct primitive', direct_counts
    start = State(inputs, tuple(), _score(inputs, targets))
    beam = [start]
    cache = {_grid_key(inputs): 0}
    chain_counts = direct_counts
    best = start.score

    for depth in range(1, max_depth + 1):
        next_states: list[State] = []
        include_expensive = depth <= expensive_depth
        for state in beam:
            for prim in _candidate_primitives(state.grids, targets, generator_budget, include_expensive):
                try:
                    grids = tuple(prim.fn(g) for g in state.grids)
                except Exception:
                    continue
                if any(g.ndim != 2 or not g.size or max(*g.shape) > 30 for g in grids):
                    continue
                score = _score(grids, targets)
                pipeline = state.pipeline + (prim,)
                key = _grid_key(grids)
                if cache.get(key, 10**9) <= score:
                    continue
                cache[key] = score
                chain = ' | '.join(p.name for p in pipeline)
                chain_counts[chain] += 1
                best = min(best, score)
                if score == 0 and _validate_pipeline(task, pipeline):
                    return pipeline, depth, 'validated train+test+arc-gen in Python', chain_counts
                next_states.append(State(grids, pipeline, score))
        next_states.sort(key=lambda s: (s.score, len(s.pipeline), _pipeline_text(s.pipeline)))
        beam = next_states[:beam_size]
        if not beam:
            break
    return None, 0, f'no validated pipeline; best_train_score={best}', chain_counts


def _pipeline_text(pipeline: tuple[Primitive, ...]) -> str:
    return ' | '.join(prim.name for prim in pipeline)


def _pipeline_params(pipeline: tuple[Primitive, ...]) -> str:
    return json.dumps([prim.params for prim in pipeline], sort_keys=True, default=str)


def _pipeline_family(pipeline: tuple[Primitive, ...]) -> str:
    return ' | '.join(prim.family for prim in pipeline)


def _estimated_cost(pipeline: tuple[Primitive, ...]) -> int:
    return sum(1 + len(p.params) for p in pipeline)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--report', default='submissions/report.csv')
    ap.add_argument('--out', default='submissions/python_solved_pipelines.csv')
    ap.add_argument('--max-depth', type=int, default=4)
    ap.add_argument('--beam-size', type=int, default=40)
    ap.add_argument('--task-limit', type=int, default=0)
    ap.add_argument('--skip-solved', action='store_true')
    ap.add_argument('--exact-generator-budget', type=int, default=DEFAULT_EXACT_GENERATOR_BUDGET)
    ap.add_argument('--expensive-depth', type=int, default=1)
    ap.add_argument('--progress-every', type=int, default=25)
    args = ap.parse_args()

    solved_report = _read_report_solved(Path(args.report)) if args.skip_solved else set()
    rows = []
    python_solves = []
    likely_exportable = []
    recurring = Counter()
    family_counts = Counter()
    paths = [p for p in list_task_files(args.data_dir) if p.stem not in solved_report]
    if args.task_limit:
        paths = paths[:args.task_limit]

    for idx, path in enumerate(paths, start=1):
        task = load_task(path)
        pipeline, depth, reason, chain_counts = search_task(
            task,
            args.max_depth,
            args.beam_size,
            args.exact_generator_budget,
            args.expensive_depth,
        )
        recurring.update(chain_counts)
        if pipeline:
            pipeline_name = _pipeline_text(pipeline)
            family = _pipeline_family(pipeline)
            exportable = all(p.exportable for p in pipeline)
            python_solves.append(path.stem)
            family_counts[family] += 1
            if exportable:
                likely_exportable.append(path.stem)
            rows.append({
                'task_id': path.stem,
                'solved': 'yes',
                'pipeline': pipeline_name,
                'params': _pipeline_params(pipeline),
                'depth': depth,
                'estimated_cost': _estimated_cost(pipeline),
                'likely_onnx_exportable': 'yes' if exportable else 'no',
                'family': family,
                'reason': reason,
            })
        else:
            rows.append({
                'task_id': path.stem,
                'solved': 'no',
                'pipeline': '',
                'params': '',
                'depth': '',
                'estimated_cost': '',
                'likely_onnx_exportable': 'no',
                'family': '',
                'reason': reason,
            })
        if args.progress_every and idx % args.progress_every == 0:
            print(f'progress: {idx}/{len(paths)} tasks; python_solves={len(python_solves)}', flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f'results: {out}')
    print(f'Python-level solves count: {len(python_solves)}')
    print('task ids:', ', '.join(python_solves) or 'none')
    print(f'likely ONNX-exportable count: {len(likely_exportable)}')
    print('likely ONNX-exportable task ids:', ', '.join(likely_exportable) or 'none')
    print('top pipeline patterns:')
    for chain, count in recurring.most_common(20):
        print(f'  {count}: {chain}')
    print('solved pipeline families:')
    for family, count in family_counts.most_common(20):
        print(f'  {count}: {family}')
    print('recommended exporter families:')
    for family, count in family_counts.most_common(8):
        print(f'  {family}: {count}')


if __name__ == '__main__':
    main()
