from __future__ import annotations

import argparse
import csv
import json
import time
import datetime
import os
import tempfile
import signal
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Any

import numpy as np
from tqdm import tqdm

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
    'likely_onnx_exportable', 'family', 'reason', 'score',
]
SAFE_EXPORT_KINDS = {'conv1x1_recolor', 'spatial', 'flood_fill_regions'}
DEFAULT_EXACT_GENERATOR_BUDGET = 1200
HIGH_YIELD_FAMILIES = {
    'crop_pad': 0,
    'symmetry': 1,
    'component_crop': 2,
    'fill_holes': 3,
    'gravity': 4,
    'bbox': 5,
    'line': 6,
    'existing_rule': 7,
}
LOW_YIELD_FAST_FAMILIES = {'count_pattern', 'paste_object', 'translate_object', 'copy_paste', 'object_sorting'}
PROMISING_FAMILIES = {
    'crop_pad | symmetry',
    'component_crop',
    'fill_holes',
    'gravity',
    'bbox',
    'line',
}


class TaskTimeout(Exception):
    pass


def _raise_timeout(signum, frame) -> None:
    raise TaskTimeout('task timeout exceeded')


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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True, default=str))


def _write_results_csv(path: Path, results: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for tid in sorted(results.keys()):
                writer.writerow(results[tid])
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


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
        exportable=rule.export_kind in SAFE_EXPORT_KINDS or rule.name == 'fill_holes',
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


def _auto_rule_primitives(
    inputs: tuple[np.ndarray, ...],
    targets: tuple[np.ndarray, ...],
    generator_budget: int,
    fast_mode: bool = False,
) -> list[Primitive]:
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
        if fast_mode and family in LOW_YIELD_FAST_FAMILIES:
            continue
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
    fast_mode: bool = False,
) -> list[Primitive]:
    prims = []
    prims.extend(_spatial_primitives(inputs, targets))
    prims.extend(_symmetry_primitives())
    prims.extend(_same_size_primitives(inputs, targets))
    input_colors = sorted({int(v) for a in inputs for v in np.unique(a) if int(v) != 0})
    target_colors = sorted({int(v) for b in targets for v in np.unique(b) if int(v) != 0})
    prims.extend(_line_primitives_for_colors(input_colors, target_colors or input_colors))
    prims.extend(_gravity_primitives())
    if not fast_mode:
        prims.extend(_count_pattern_primitives(inputs, targets))
    if include_expensive:
        if not fast_mode:
            prims.extend(_object_primitives(inputs, targets))
        prims.extend(_auto_rule_primitives(inputs, targets, generator_budget, fast_mode=fast_mode))
    recolor = _fit_global_recolor(inputs, targets)
    if recolor:
        prims.append(recolor)

    seen = set()
    unique = []
    for prim in prims:
        if fast_mode and prim.family in LOW_YIELD_FAST_FAMILIES:
            continue
        key = (prim.name, json.dumps(prim.params, sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            unique.append(prim)
    unique.sort(key=_primitive_priority)
    return unique


def search_task(
    task: dict,
    max_depth: int,
    beam_size: int,
    generator_budget: int,
    expensive_depth: int,
    fast_mode: bool = False,
    live_stats: dict | None = None,
) -> tuple[tuple[Primitive, ...] | None, int, str, Counter, int, int]:
    train = list(iter_pairs(task, ('train',)))
    if not train:
        return None, 0, 'no train pairs', Counter(), 0, 0
    inputs = tuple(np.asarray(pair['input'], dtype=int) for pair in train)
    targets = tuple(np.asarray(pair['output'], dtype=int) for pair in train)
    direct_counts = Counter()
    candidates_tested = 0

    # Initial Rule Checks
    auto_rules = _auto_rule_primitives(inputs, targets, generator_budget, fast_mode=fast_mode)
    candidates_tested += len(auto_rules)
    if live_stats is not None:
        live_stats['candidates_tested'] += len(auto_rules)
    for prim in auto_rules:
        direct_counts[prim.name] += 1
        try:
            grids = tuple(prim.fn(g) for g in inputs)
        except Exception:
            continue
        if all(np.array_equal(g, t) for g, t in zip(grids, targets)) and _validate_pipeline(task, (prim,)):
            return (prim,), 1, 'validated train+test+arc-gen in Python via direct primitive', direct_counts, 0, candidates_tested
    
    basic_prims = (
        _spatial_primitives(inputs, targets)
        + _symmetry_primitives()
        + _same_size_primitives(inputs, targets)
        + _gravity_primitives()
    )
    if not fast_mode:
        basic_prims += _count_pattern_primitives(inputs, targets)
    basic_prims.sort(key=_primitive_priority)
    candidates_tested += len(basic_prims)
    if live_stats is not None:
        live_stats['candidates_tested'] += len(basic_prims)
    for prim in basic_prims:
        direct_counts[prim.name] += 1
        try:
            grids = tuple(prim.fn(g) for g in inputs)
        except Exception:
            continue
        if all(np.array_equal(g, t) for g, t in zip(grids, targets)) and _validate_pipeline(task, (prim,)):
            return (prim,), 1, 'validated train+test+arc-gen in Python via direct primitive', direct_counts, 0, candidates_tested
    
    start = State(inputs, tuple(), _score(inputs, targets))
    beam = [start]
    seen_states = {_grid_key(inputs)}
    chain_counts = direct_counts
    best = start.score

    for depth in range(1, max_depth + 1):
        next_states: list[State] = []
        include_expensive = depth <= expensive_depth
        for state in beam:
            prims = _candidate_primitives(state.grids, targets, generator_budget, include_expensive, fast_mode=fast_mode)
            candidates_tested += len(prims)
            if live_stats is not None:
                live_stats['candidates_tested'] += len(prims)
            for prim in prims:
                try:
                    grids = tuple(prim.fn(g) for g in state.grids)
                except Exception:
                    continue
                if any(g.ndim != 2 or not g.size or max(*g.shape) > 30 for g in grids):
                    continue
                score = _score(grids, targets)
                pipeline = state.pipeline + (prim,)
                key = _grid_key(grids)
                if key in seen_states:
                    continue
                seen_states.add(key)
                chain = ' | '.join(p.name for p in pipeline)
                chain_counts[chain] += 1
                best = min(best, score)
                if score == 0 and _validate_pipeline(task, pipeline):
                    return pipeline, depth, 'validated train+test+arc-gen in Python', chain_counts, 0, candidates_tested
                next_states.append(State(grids, pipeline, score))
        next_states.sort(key=lambda s: (s.score, _pipeline_priority(s.pipeline), len(s.pipeline), _pipeline_text(s.pipeline)))
        beam = next_states[:beam_size]
        if not beam:
            break
    return None, 0, f'no validated pipeline; best_train_score={best}', chain_counts, best, candidates_tested


def _pipeline_text(pipeline: tuple[Primitive, ...]) -> str:
    return ' | '.join(prim.name for prim in pipeline)


def _pipeline_params(pipeline: tuple[Primitive, ...]) -> str:
    return json.dumps([prim.params for prim in pipeline], sort_keys=True, default=str)


def _pipeline_family(pipeline: tuple[Primitive, ...]) -> str:
    return ' | '.join(prim.family for prim in pipeline)


def _estimated_cost(pipeline: tuple[Primitive, ...]) -> int:
    return sum(1 + len(p.params) for p in pipeline)


def _primitive_priority(prim: Primitive) -> tuple[int, str, str]:
    return (HIGH_YIELD_FAMILIES.get(prim.family, 50), prim.name, json.dumps(prim.params, sort_keys=True, default=str))


def _pipeline_priority(pipeline: tuple[Primitive, ...]) -> int:
    if not pipeline:
        return 0
    return sum(HIGH_YIELD_FAMILIES.get(p.family, 50) for p in pipeline)


def _is_promising_row(row: dict) -> bool:
    family = row.get('family') or ''
    reason = row.get('reason') or ''
    if any(family.startswith(prefix) or prefix in family for prefix in PROMISING_FAMILIES):
        return True
    return any(prefix in reason for prefix in ('best_train_score=0', 'best_train_score=1', 'best_train_score=2'))


def _pipeline_exportable(pipeline: tuple[Primitive, ...]) -> bool:
    return all(p.exportable for p in pipeline)


def _row_from_search(path: Path, pipeline: tuple[Primitive, ...] | None, depth: int, reason: str, best_score: int) -> dict:
    row = {
        'task_id': path.stem,
        'solved': 'no',
        'pipeline': '',
        'params': '',
        'depth': '',
        'estimated_cost': '',
        'likely_onnx_exportable': 'no',
        'family': '',
        'reason': reason,
        'score': best_score,
    }
    if pipeline:
        row.update({
            'solved': 'yes',
            'pipeline': _pipeline_text(pipeline),
            'params': _pipeline_params(pipeline),
            'depth': depth,
            'estimated_cost': _estimated_cost(pipeline),
            'likely_onnx_exportable': 'yes' if _pipeline_exportable(pipeline) else 'no',
            'family': _pipeline_family(pipeline),
            'score': 0,
        })
    return row


def _search_one_task(payload: dict) -> dict:
    path = Path(payload['path'])
    started = time.time()
    timeout_seconds = int(payload.get('task_timeout_seconds') or 0)
    old_handler = None
    try:
        if timeout_seconds > 0:
            old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
            signal.alarm(timeout_seconds)
        task = load_task(path)
        requested_depth = int(payload['max_depth'])
        first_depth = requested_depth
        if requested_depth > 4 and not bool(payload.get('promising', False)):
            first_depth = 4
        pipeline, depth, reason, chain_counts, best_score, candidates = search_task(
            task,
            first_depth,
            int(payload['beam_size']),
            int(payload['generator_budget']),
            int(payload['expensive_depth']),
            fast_mode=bool(payload.get('fast_mode', False)),
            live_stats=None,
        )
        row = _row_from_search(path, pipeline, depth, reason, best_score)
        if not pipeline and requested_depth > first_depth and _is_promising_row(row):
            pipeline2, depth2, reason2, chain_counts2, best_score2, candidates2 = search_task(
                task,
                requested_depth,
                int(payload['beam_size']),
                int(payload['generator_budget']),
                int(payload['expensive_depth']),
                fast_mode=bool(payload.get('fast_mode', False)),
                live_stats=None,
            )
            chain_counts.update(chain_counts2)
            candidates += candidates2
            if pipeline2 or best_score2 <= best_score:
                pipeline, depth, reason, best_score = pipeline2, depth2, reason2, best_score2
                row = _row_from_search(path, pipeline, depth, reason, best_score)
        return {
            'task_id': path.stem,
            'row': row,
            'chain_counts': dict(chain_counts),
            'candidates_tested': candidates,
            'elapsed_seconds': time.time() - started,
            'error': '',
        }
    except BaseException as exc:
        return {
            'task_id': path.stem,
            'row': {
                'task_id': path.stem,
                'solved': 'no',
                'pipeline': '',
                'params': '',
                'depth': '',
                'estimated_cost': '',
                'likely_onnx_exportable': 'no',
                'family': '',
                'reason': f'worker_error:{type(exc).__name__}:{exc}',
                'score': '',
            },
            'chain_counts': {},
            'candidates_tested': 0,
            'elapsed_seconds': time.time() - started,
            'error': f'{type(exc).__name__}: {exc}',
        }
    finally:
        if timeout_seconds > 0:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--report', default='submissions/report.csv')
    ap.add_argument('--out', default='submissions/python_solved_pipelines.csv')
    ap.add_argument('--max-depth', type=int, default=4)
    ap.add_argument('--beam-size', type=int, default=40)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--fast-mode', action='store_true')
    ap.add_argument('--task-timeout-seconds', type=int, default=0)
    ap.add_argument('--task-limit', type=int, default=0)
    ap.add_argument('--skip-solved', action='store_true')
    ap.add_argument('--exact-generator-budget', type=int, default=DEFAULT_EXACT_GENERATOR_BUDGET)
    ap.add_argument('--expensive-depth', type=int, default=1)
    ap.add_argument('--progress-every', type=int, default=25)
    ap.add_argument('--time-limit-minutes', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--checkpoint', default='submissions/search_checkpoint.json')
    ap.add_argument('--live-status', default='submissions/live_status.json')
    ap.add_argument('--summary', default='submissions/morning_summary.md')
    args = ap.parse_args()

    if args.fast_mode:
        args.beam_size = 80
        args.expensive_depth = min(args.expensive_depth, 1)

    start_time = time.time()
    time_limit_sec = args.time_limit_minutes * 60 if args.time_limit_minutes > 0 else float('inf')
    
    checkpoint_path = Path(args.checkpoint)
    live_status_path = Path(args.live_status)
    summary_path = Path(args.summary)
    out_path = Path(args.out)
    
    results: dict[str, dict] = {}
    completed: set[str] = set()
    python_solves = []
    likely_exportable = []
    recurring = Counter()
    family_counts = Counter()
    leaderboard = [] # (score, task_id)
    total_candidates = 0
    total_worker_seconds = 0.0
    errors: list[str] = []
    
    if args.resume and checkpoint_path.exists():
        print(f'Resuming from checkpoint: {checkpoint_path}')
        with checkpoint_path.open() as f:
            cp = json.load(f)
            results = cp.get('results', {})
            completed = set(cp.get('completed', results.keys()))
            python_solves = cp.get('solves', [])
            likely_exportable = cp.get('exportable', [])
            recurring = Counter(cp.get('recurring', {}))
            family_counts = Counter(cp.get('families', {}))
            leaderboard = cp.get('leaderboard', [])
            total_candidates = int(cp.get('candidates_tested', 0))
            total_worker_seconds = float(cp.get('worker_seconds', 0.0))
            errors = list(cp.get('errors', []))[-20:]

    solved_report = _read_report_solved(Path(args.report)) if args.skip_solved else set()
    all_paths = [p for p in list_task_files(args.data_dir)]
    paths_to_process = [p for p in all_paths if p.stem not in solved_report and p.stem not in completed]
    if args.task_limit:
        paths_to_process = paths_to_process[:args.task_limit]

    total_tasks = len(paths_to_process)
    pbar = tqdm(total=total_tasks, desc="Searching ARC Tasks")
    
    live_stats = {
        'start_time': start_time,
        'tasks_processed': len(completed),
        'total_tasks': total_tasks,
        'solves': len(python_solves),
        'candidates_tested': total_candidates,
        'current_task': '',
        'eta': '',
        'workers': args.workers,
        'fast_mode': args.fast_mode,
        'errors': errors[-10:],
    }

    try:
        payloads = []
        prior_rows = {}
        if Path(args.out).exists():
            try:
                with Path(args.out).open() as f:
                    prior_rows = {r['task_id']: r for r in csv.DictReader(f)}
            except Exception:
                prior_rows = {}
        for path in paths_to_process:
            prior = prior_rows.get(path.stem, {})
            promising = bool(prior and _is_promising_row(prior))
            payloads.append({
                'path': str(path),
                'max_depth': args.max_depth,
                'beam_size': args.beam_size,
                'generator_budget': args.exact_generator_budget,
                'expensive_depth': args.expensive_depth,
                'fast_mode': args.fast_mode,
                'promising': promising,
                'task_timeout_seconds': args.task_timeout_seconds,
            })

        workers = max(1, int(args.workers))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_search_one_task, payload): payload for payload in payloads}
            for done_count, fut in enumerate(as_completed(futures), start=1):
                if time.time() - start_time > time_limit_sec:
                    print("\nTime limit reached. Cancelling queued work.")
                    for pending in futures:
                        if not pending.done():
                            pending.cancel()
                    break
                try:
                    result = fut.result()
                except BaseException as exc:
                    path = Path(futures[fut]['path'])
                    result = {
                        'task_id': path.stem,
                        'row': {
                            'task_id': path.stem,
                            'solved': 'no',
                            'pipeline': '',
                            'params': '',
                            'depth': '',
                            'estimated_cost': '',
                            'likely_onnx_exportable': 'no',
                            'family': '',
                            'reason': f'future_error:{type(exc).__name__}:{exc}',
                            'score': '',
                        },
                        'chain_counts': {},
                        'candidates_tested': 0,
                        'elapsed_seconds': 0.0,
                        'error': f'{path.stem}: {type(exc).__name__}: {exc}',
                    }

                row = result['row']
                tid = result['task_id']
                results[tid] = row
                completed.add(tid)
                recurring.update(result.get('chain_counts', {}))
                total_candidates += int(result.get('candidates_tested', 0))
                total_worker_seconds += float(result.get('elapsed_seconds', 0.0))
                if result.get('error'):
                    errors.append(f'{tid}: {result["error"]}')
                    errors = errors[-20:]

                if row.get('solved') == 'yes':
                    if tid not in python_solves:
                        python_solves.append(tid)
                    family_counts[row.get('family', '')] += 1
                    if row.get('likely_onnx_exportable') == 'yes' and tid not in likely_exportable:
                        likely_exportable.append(tid)
                else:
                    try:
                        score = int(row.get('score') or 10**9)
                    except ValueError:
                        score = 10**9
                    leaderboard.append((score, tid))
                    leaderboard.sort()
                    leaderboard = leaderboard[:20]

                elapsed = time.time() - start_time
                processed_now = len(completed)
                candidates_per_sec = total_candidates / max(1, elapsed)
                tasks_per_min = done_count / max(1, elapsed) * 60
                solves_per_hour = len(python_solves) / max(1, elapsed) * 3600
                avg_task_time = elapsed / max(1, done_count)
                eta_sec = avg_task_time * max(0, total_tasks - done_count)
                live_stats.update({
                    'tasks_processed': processed_now,
                    'current_task': tid,
                    'solves': len(python_solves),
                    'candidates_tested': total_candidates,
                    'eta': str(datetime.timedelta(seconds=int(eta_sec))),
                    'candidates_per_sec': f'{candidates_per_sec:.1f}',
                    'tasks_per_min': f'{tasks_per_min:.2f}',
                    'solves_per_hour': f'{solves_per_hour:.2f}',
                    'errors': errors[-10:],
                })
                _atomic_write_json(live_status_path, live_stats)
                _write_results_csv(out_path, results)

                if done_count % 10 == 0 or done_count == total_tasks:
                    cp_data = {
                        'results': results,
                        'completed': sorted(completed),
                        'solves': python_solves,
                        'exportable': likely_exportable,
                        'recurring': dict(recurring),
                        'families': dict(family_counts),
                        'leaderboard': leaderboard,
                        'candidates_tested': total_candidates,
                        'worker_seconds': total_worker_seconds,
                        'errors': errors[-20:],
                    }
                    _atomic_write_json(checkpoint_path, cp_data)

                pbar.update(1)
                pbar.set_postfix(solves=len(python_solves), c_sec=f'{candidates_per_sec:.1f}', t_min=f'{tasks_per_min:.1f}')

    except KeyboardInterrupt:
        print("\nSearch interrupted by user.")
    finally:
        pbar.close()
        
        # Write Final CSV
        _write_results_csv(out_path, results)
        cp_data = {
            'results': results,
            'completed': sorted(completed),
            'solves': python_solves,
            'exportable': likely_exportable,
            'recurring': dict(recurring),
            'families': dict(family_counts),
            'leaderboard': leaderboard,
            'candidates_tested': total_candidates,
            'worker_seconds': total_worker_seconds,
            'errors': errors[-20:],
        }
        _atomic_write_json(checkpoint_path, cp_data)
        
        # Write Summary MD
        with summary_path.open('w') as f:
            f.write(f'# ARC Search Summary - {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}\n\n')
            f.write(f'- **Total Tasks**: {len(all_paths)}\n')
            f.write(f'- **Processed**: {len(results)}\n')
            f.write(f'- **Python Solves**: {len(python_solves)}\n')
            f.write(f'- **Likely Exportable**: {len(likely_exportable)}\n')
            f.write(f'- **Candidates Tested**: {total_candidates}\n')
            elapsed = time.time() - start_time
            f.write(f'- **Total Duration**: {str(datetime.timedelta(seconds=int(elapsed)))}\n')
            f.write(f'- **Tasks/min**: {len(completed) / max(1, elapsed) * 60:.2f}\n')
            f.write(f'- **Candidates/sec**: {total_candidates / max(1, elapsed):.1f}\n')
            f.write(f'- **Solves/hour**: {len(python_solves) / max(1, elapsed) * 3600:.2f}\n')
            if total_worker_seconds:
                f.write(f'- **Parallel Speedup Estimate**: {total_worker_seconds / max(1, elapsed):.2f}x\n')
            f.write('\n')
            
            f.write('## Top Near-Matches (Leaderboard)\n\n')
            f.write('| Task ID | Best Score |\n| :--- | :--- |\n')
            for score, tid in leaderboard:
                f.write(f'| {tid} | {score} |\n')
            f.write('\n')
            
            f.write('## Top Pipeline Patterns\n\n')
            for chain, count in recurring.most_common(15):
                f.write(f'- **{count}**: `{chain}`\n')
            f.write('\n')
            
            f.write('## Solved Families\n\n')
            for family, count in family_counts.most_common(10):
                f.write(f'- **{count}**: `{family}`\n')

        print(f'\nSearch finished. Results in {out_path}')
        print(f'Summary in {summary_path}')
        elapsed = time.time() - start_time
        print(f'Tasks/min: {len(completed) / max(1, elapsed) * 60:.2f}')
        print(f'Candidates/sec: {total_candidates / max(1, elapsed):.1f}')
        print(f'Solves/hour: {len(python_solves) / max(1, elapsed) * 3600:.2f}')
        if total_worker_seconds:
            print(f'Parallel speedup estimate: {total_worker_seconds / max(1, elapsed):.2f}x')


if __name__ == '__main__':
    main()
