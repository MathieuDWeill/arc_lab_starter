from __future__ import annotations
import argparse
import csv
import json
import logging
import os
import signal
import shutil
import tempfile
import time
import zipfile
from contextlib import contextmanager
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import onnx
import onnxruntime as ort
from arc_lab.grid import one_hot_30
from arc_lab.io import iter_pairs, list_task_files, load_task
from arc_lab.make_submission import BANNED_OPS, MAX_BYTES, _export, _onnx_stats
from arc_lab.rules import FINDERS
from arc_lab.rules.base import RuleResult


FIELDNAMES = ['task_id', 'solved', 'family', 'rule', 'params', 'onnx_path', 'onnx_size', 'reason', 'elapsed_seconds']
EXPORTABLE_KINDS = {'conv1x1_recolor', 'spatial'}
ALL_FAMILIES = [
    'existing', 'local_recolor', 'pattern3x3', 'crop_pad', 'bbox_fill',
    'line_extension', 'component_recolor', 'marker_stencil',
    'symmetry_completion', 'object_copy_paste', 'gravity', 'flood_fill_regions',
    'scale_repeat', 'object_sorting',
]


def _read_report_solved(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {row['task'] for row in csv.DictReader(f) if row.get('status') == 'ok' and row.get('file')}


def _best_report_path(path: Path) -> Path:
    candidates = [path]
    submissions_report = Path('submissions') / path.name
    if submissions_report != path:
        candidates.append(submissions_report)
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return path
    return max(existing, key=lambda p: len(_read_report_solved(p)))


def _read_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {
            row['task_id']
            for row in csv.DictReader(f)
            if row.get('task_id') and row.get('solved') in {'yes', 'no', 'error', 'timeout'}
        }


def _append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_write_json(path: Path, data: dict) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [dict(row) for row in csv.DictReader(f)]


def _write_rows_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, '') for name in FIELDNAMES})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TimeoutExpired(RuntimeError):
    pass


def _raise_keyboard_interrupt(_signum, _frame):
    raise KeyboardInterrupt


@contextmanager
def _timeout(seconds: float | int | None, label: str):
    seconds = float(seconds or 0)
    if seconds <= 0:
        yield
        return
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, seconds)

    def handler(_signum, _frame):
        raise TimeoutExpired(f'{label} timed out after {seconds:g}s')

    signal.signal(signal.SIGALRM, handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])


def _setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('arc_lab.auto_search')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(out_dir / 'auto_search.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler)
    return logger


class RunState:
    def __init__(self, out_dir: Path, results_path: Path, checkpoint_interval: int, logger: logging.Logger):
        self.out_dir = out_dir
        self.results_path = results_path
        self.heartbeat_path = out_dir / 'live_status.json'
        self.snapshots_dir = out_dir / 'snapshots'
        self.checkpoint_interval = max(1, int(checkpoint_interval))
        self.logger = logger
        self.rows = _read_rows(results_path)
        self.completed = {
            row['task_id']
            for row in self.rows
            if row.get('task_id') and row.get('solved') in {'yes', 'no', 'error', 'timeout'}
        }
        self.recent_errors: deque[str] = deque(maxlen=20)
        self.candidates_since_flush = 0
        self.candidates_since_heartbeat = 0
        self.candidates_tested = 0
        self.solved_count = sum(1 for row in self.rows if row.get('solved') == 'yes')
        self.latest_solved_onnx = next((row.get('onnx_path', '') for row in reversed(self.rows) if row.get('solved') == 'yes'), '')
        self.latest_solved_task = next((row.get('task_id', '') for row in reversed(self.rows) if row.get('solved') == 'yes'), '')
        self.total_tasks = 0
        self.completed_tasks = 0
        self.last_snapshot = time.monotonic()
        self.started_at = time.monotonic()
        self.start_time = _utc_now()

    def add_error(self, message: str) -> None:
        self.recent_errors.append(message)
        self.logger.exception(message) if logging.getLogger().isEnabledFor(logging.DEBUG) else self.logger.error(message)

    def add_row(self, row: dict) -> None:
        self.rows.append(row)
        if row.get('task_id') and row.get('solved') in {'yes', 'no', 'error', 'timeout'}:
            self.completed.add(row['task_id'])
        if row.get('solved') == 'yes':
            self.solved_count += 1
            self.latest_solved_onnx = row.get('onnx_path', '')
            self.latest_solved_task = row.get('task_id', '')
        self.flush()

    def candidate_tick(self) -> bool:
        self.candidates_tested += 1
        self.candidates_since_flush += 1
        self.candidates_since_heartbeat += 1
        if self.candidates_since_flush >= self.checkpoint_interval:
            self.flush()
            self.candidates_since_flush = 0
        if self.candidates_since_heartbeat >= 100:
            self.candidates_since_heartbeat = 0
            return True
        return False

    def flush(self) -> None:
        _write_rows_atomic(self.results_path, self.rows)

    def heartbeat(self, current_task: str, current_family: str, counts: Counter) -> None:
        data = {
            'current_task': current_task,
            'total_tasks': self.total_tasks,
            'completed_tasks': self.completed_tasks,
            'elapsed_time': round(time.monotonic() - self.started_at, 3),
            'solved_count': self.solved_count,
            'candidates_tested': self.candidates_tested,
            'start_time': self.start_time,
            'last_update_time': _utc_now(),
            'current_family': current_family,
            'recent_errors': list(self.recent_errors),
            'latest_solved_onnx': self.latest_solved_onnx,
            'latest_solved_task': self.latest_solved_task,
            'candidate_counts': {k.removeprefix('candidates:'): v for k, v in counts.items() if k.startswith('candidates:')},
            'rejection_reasons': {k.removeprefix('reject:'): v for k, v in counts.items() if k.startswith('reject:')},
        }
        _atomic_write_json(self.heartbeat_path, data)
        if time.monotonic() - self.last_snapshot >= 300:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            snap = self.snapshots_dir / f'status_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            _atomic_write_json(snap, data)
            self.last_snapshot = time.monotonic()


def _validate_runtime(task: dict, onnx_path: Path) -> bool:
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    for pair in iter_pairs(task):
        y = sess.run(None, {'input': one_hot_30(pair['input'])})[0]
        expected = one_hot_30(pair['output'])
        if not np.array_equal(y, expected):
            return False
    return True


def _np_grid(g):
    return np.asarray(g, dtype=int)


def _grid(a: np.ndarray):
    return a.astype(int).tolist()


def _pairs(task: dict, parts=('train',)):
    return [(_np_grid(p['input']), _np_grid(p['output'])) for p in iter_pairs(task, parts)]


def _match_pairs(pairs, fn) -> bool:
    return all(np.array_equal(fn(a), b) for a, b in pairs)


def _same_pair_shapes(pairs) -> bool:
    return bool(pairs) and all(a.shape == b.shape and max(*a.shape) <= 30 for a, b in pairs)


def _neighbor_count(a: np.ndarray, color: int, mode: str) -> np.ndarray:
    h, w = a.shape
    out = np.zeros((h, w), dtype=int)
    dirs = []
    if mode in {'any', 'orthogonal'}:
        dirs += [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if mode in {'any', 'diagonal'}:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for dr, dc in dirs:
        sr0, sr1 = max(0, -dr), min(h, h - dr)
        sc0, sc1 = max(0, -dc), min(w, w - dc)
        out[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] += a[sr0:sr1, sc0:sc1] == color
    return out


def _rule(name: str, params: dict, fn, reason: str, export_kind='spatial') -> RuleResult:
    return RuleResult(name=name, params=params, predict=lambda g: _grid(fn(_np_grid(g))), export_kind=export_kind, reason=reason)


def _gen_local_recolor(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    colors = range(10)
    for src in colors:
        for dst in colors:
            for adj in colors:
                for condition in ('any4', 'any8', 'exact_count_1', 'exact_count_2', 'exact_count_ge1'):
                    def fn(a, src=src, dst=dst, adj=adj, condition=condition):
                        out = a.copy()
                        mode = 'orthogonal' if condition == 'any4' else 'any'
                        n = _neighbor_count(a, adj, mode)
                        if condition in {'any4', 'any8', 'exact_count_ge1'}:
                            cond = n >= 1
                        elif condition == 'exact_count_1':
                            cond = n == 1
                        else:
                            cond = n == 2
                        out[(a == src) & cond] = dst
                        return out
                    if dst == src or not _match_pairs(train, fn):
                        yield None
                        continue
                    if condition == 'any4':
                        params = {'kind': 'adjacent_recolor', 'h': 30, 'w': 30, 'src': src, 'dst': dst, 'adj': adj, 'mode': 'orthogonal', 'threshold': 1}
                        export_kind = 'spatial'
                    elif condition in {'any8', 'exact_count_ge1'}:
                        params = {'kind': 'adjacent_recolor', 'h': 30, 'w': 30, 'src': src, 'dst': dst, 'adj': adj, 'mode': 'any', 'threshold': 1}
                        export_kind = 'spatial'
                    else:
                        params = {'kind': 'local_recolor_exact_count', 'src': src, 'dst': dst, 'adj': adj, 'condition': condition}
                        export_kind = 'diagnostic'
                    reason = f'train-fit local recolor {src}->{dst}, condition={condition}, neighbor color {adj}'
                    yield _rule('search_local_recolor', params, fn, reason, export_kind=export_kind)


def _context(a: np.ndarray, r: int, c: int) -> list[int]:
    vals = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = r + dr, c + dc
            vals.append(int(a[rr, cc]) if 0 <= rr < a.shape[0] and 0 <= cc < a.shape[1] else -2)
    return vals


def _wildcard_patterns(base: list[int]) -> list[list[int]]:
    fixed = [i for i, v in enumerate(base) if i != 4 and v >= 0]
    variants = {tuple(base)}
    for i in fixed:
        p = [-1] * 9
        p[4] = base[4]
        p[i] = base[i]
        variants.add(tuple(p))
    for i, j in zip(fixed, fixed[1:]):
        p = [-1] * 9
        p[4] = base[4]
        p[i] = base[i]
        p[j] = base[j]
        variants.add(tuple(p))
    for group in ((1, 3, 5, 7), (0, 2, 6, 8), (0, 1, 2), (6, 7, 8), (0, 3, 6), (2, 5, 8)):
        p = [-1] * 9
        p[4] = base[4]
        for i in group:
            if base[i] >= 0:
                p[i] = base[i]
        if sum(v >= 0 for v in p) > 1:
            variants.add(tuple(p))
    return [list(p) for p in sorted(variants)]


def _gen_pattern3x3(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    transitions = Counter()
    changed_contexts: dict[tuple[int, int], list[list[int]]] = {}
    for a, b in train:
        rows, cols = np.where(a != b)
        for r, c in zip(rows, cols):
            key = (int(a[r, c]), int(b[r, c]))
            transitions[key] += 1
            changed_contexts.setdefault(key, []).append(_context(a, int(r), int(c)))
    for (src, dst), _count in transitions.most_common(50):
        ctxs = changed_contexts[(src, dst)]
        if not ctxs or src == dst:
            continue
        base = []
        for pos in range(9):
            vals = {ctx[pos] for ctx in ctxs}
            base.append(vals.pop() if len(vals) == 1 and -2 not in vals else -1)
        base[4] = src
        for pattern in _wildcard_patterns(base):
            if sum(v >= 0 for v in pattern) < 2:
                yield None
                continue
            def fn(a, src=src, dst=dst, pattern=tuple(pattern)):
                out = a.copy()
                for r in range(a.shape[0]):
                    for c in range(a.shape[1]):
                        if a[r, c] != src:
                            continue
                        ctx = _context(a, r, c)
                        if all(p < 0 or ctx[i] == p for i, p in enumerate(pattern)):
                            out[r, c] = dst
                return out
            if _match_pairs(train, fn):
                params = {'kind': 'pattern_recolor', 'h': 30, 'w': 30, 'src': src, 'dst': dst, 'pattern': pattern}
                reason = f'train-fit 3x3 pattern recolor {src}->{dst} pattern={pattern}'
                yield _rule('search_pattern3x3', params, fn, reason)
            else:
                yield None


def _gen_crop_pad(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not train:
        return
    in_shapes = {a.shape for a, _ in train}
    out_shapes = {b.shape for _, b in train}
    if len(in_shapes) != 1 or len(out_shapes) != 1:
        return
    h, w = next(iter(in_shapes))
    oh, ow = next(iter(out_shapes))
    if oh > h or ow > w or max(h, w, oh, ow) > 30:
        return
    for r0 in range(h - oh + 1):
        for c0 in range(w - ow + 1):
            def fn(a, r0=r0, c0=c0, oh=oh, ow=ow):
                return a[r0:r0 + oh, c0:c0 + ow]
            if _match_pairs(train, fn):
                params = {'kind': 'crop', 'h': h, 'w': w, 'r0': r0, 'c0': c0, 'oh': oh, 'ow': ow}
                yield _rule('search_fixed_crop', params, fn, f'train-fit fixed crop r={r0}, c={c0}, h={oh}, w={ow}')
            else:
                yield None
    for color in [None, *range(1, 10)]:
        for pad in (False, True):
            def fn(a, color=color, pad=pad):
                mask = a != 0 if color is None else a == color
                box = _bbox(a, mask)
                if not box:
                    return a[:0, :0]
                r0, c0, r1, c1 = box
                crop = a[r0:r1, c0:c1]
                if not pad:
                    return crop
                out = np.zeros_like(a)
                out[:crop.shape[0], :crop.shape[1]] = crop
                return out
            if _match_pairs(train, fn):
                name = 'all_nonzero' if color is None else f'color_{color}'
                yield _rule(
                    'search_object_bbox_crop_diagnostic',
                    {'kind': 'object_bbox_crop', 'color': color, 'pad': pad},
                    fn,
                    f'diagnostic train-fit object bbox crop {name}, pad={pad}; dynamic bbox export not yet safe',
                    export_kind='diagnostic',
                )
            else:
                yield None


def _bbox(a: np.ndarray, mask: np.ndarray):
    rows, cols = np.where(mask)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _gen_bbox_fill(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    bbox_defs = [('nonzero', None), *[(f'color_{c}', c) for c in range(1, 10)]]
    for bbox_name, color in bbox_defs:
        for fill in range(1, 10):
            if color is not None and fill == color:
                continue
            for variant in ('inside', 'border', 'outside'):
                for target in ('background_only', 'all_cells'):
                    def fn(a, color=color, fill=fill, variant=variant, target=target):
                        out = a.copy()
                        box = _bbox(a, a != 0 if color is None else a == color)
                        if not box:
                            return out
                        r0, c0, r1, c1 = box
                        mask = np.zeros_like(a, dtype=bool)
                        if variant == 'inside':
                            mask[r0:r1, c0:c1] = True
                        elif variant == 'border':
                            mask[r0:r1, c0] = mask[r0:r1, c1 - 1] = True
                            mask[r0, c0:c1] = mask[r1 - 1, c0:c1] = True
                        else:
                            mask[:] = True
                            mask[r0:r1, c0:c1] = False
                        if target == 'background_only':
                            mask &= a == 0
                        out[mask] = fill
                        return out
                    if _match_pairs(train, fn):
                        yield _rule(
                            'search_bbox_fill_diagnostic',
                            {'kind': 'bbox_fill', 'bbox': bbox_name, 'color': color, 'fill': fill, 'variant': variant, 'target': target},
                            fn,
                            f'diagnostic train-fit bbox fill bbox={bbox_name}, fill={fill}, variant={variant}, target={target}; no safe dynamic bbox exporter',
                            export_kind='diagnostic',
                        )
                    else:
                        yield None
            for variant in ('rows', 'cols'):
                def fn(a, color=color, fill=fill, variant=variant):
                    out = a.copy()
                    box = _bbox(a, a != 0 if color is None else a == color)
                    if not box:
                        return out
                    r0, c0, r1, c1 = box
                    mask = np.zeros_like(a, dtype=bool)
                    if variant == 'interior':
                        mask[r0 + 1:r1 - 1, c0 + 1:c1 - 1] = True
                    elif variant == 'border':
                        mask[r0:r1, c0] = mask[r0:r1, c1 - 1] = True
                        mask[r0, c0:c1] = mask[r1 - 1, c0:c1] = True
                    elif variant == 'rows':
                        mask[r0:r1, c0 + 1:c1 - 1] = True
                    else:
                        mask[r0 + 1:r1 - 1, c0:c1] = True
                    out[mask & (a == 0)] = fill
                    return out
                if _match_pairs(train, fn):
                    yield _rule(
                        'search_bbox_fill_diagnostic',
                        {'kind': 'bbox_fill', 'bbox': bbox_name, 'color': color, 'fill': fill, 'variant': variant},
                        fn,
                        f'diagnostic train-fit bbox fill bbox={bbox_name}, fill={fill}, variant={variant}; no safe dynamic bbox exporter',
                        export_kind='diagnostic',
                    )
                else:
                    yield None


def _points_on_line(p0: tuple[int, int], p1: tuple[int, int], h: int, w: int, mode: str) -> list[tuple[int, int]]:
    r0, c0 = p0
    r1, c1 = p1
    dr, dc = r1 - r0, c1 - c0
    step_r = 0 if dr == 0 else dr // abs(dr)
    step_c = 0 if dc == 0 else dc // abs(dc)
    if not (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
        return []
    if mode == 'between':
        n = max(abs(dr), abs(dc))
        return [(r0 + step_r * k, c0 + step_c * k) for k in range(1, n)]
    points = []
    r, c = r0, c0
    while 0 <= r - step_r < h and 0 <= c - step_c < w:
        r -= step_r; c -= step_c
    while 0 <= r < h and 0 <= c < w:
        points.append((r, c))
        r += step_r; c += step_c
    return points


def _gen_line_diagnostics(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for marker in range(1, 10):
        for fill in range(1, 10):
            for mode in ('between', 'extend'):
                def fn(a, marker=marker, fill=fill, mode=mode):
                    out = a.copy()
                    pts = list(zip(*np.where(a == marker)))
                    for i, p0 in enumerate(pts):
                        for p1 in pts[i + 1:]:
                            for r, c in _points_on_line((int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), *a.shape, mode):
                                if out[r, c] == 0:
                                    out[r, c] = fill
                    return out
                if _match_pairs(train, fn):
                    yield _rule(
                        'search_line_extension_diagnostic',
                        {'kind': 'line_extension', 'marker': marker, 'fill': fill, 'mode': mode},
                        fn,
                        f'diagnostic train-fit line {mode} marker={marker}, fill={fill}; no compact static exporter selected',
                        export_kind='diagnostic',
                    )
                else:
                    yield None


def _components4(a: np.ndarray, color: int) -> list[list[tuple[int, int]]]:
    seen = np.zeros(a.shape, dtype=bool)
    comps = []
    for r, c in zip(*np.where(a == color)):
        if seen[r, c]:
            continue
        comp = []
        q = deque([(int(r), int(c))])
        seen[r, c] = True
        while q:
            rr, cc = q.popleft()
            comp.append((rr, cc))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < a.shape[0] and 0 <= nc < a.shape[1] and not seen[nr, nc] and a[nr, nc] == color:
                    seen[nr, nc] = True
                    q.append((nr, nc))
        comps.append(comp)
    return comps


def _gen_component_diagnostics(task: dict) -> Iterable[RuleResult]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for src in range(10):
        values = set()
        for a, b in train:
            for comp in _components4(a, src):
                changed = [(r, c) for r, c in comp if b[r, c] != a[r, c]]
                if changed:
                    rows = [r for r, _ in comp]
                    cols = [c for _, c in comp]
                    values.add(('size', len(comp)))
                    values.add(('bbox_area', (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)))
        for prop, value in values:
            for dst in range(10):
                if dst == src:
                    continue
                def fn(a, src=src, dst=dst, prop=prop, value=value):
                    out = a.copy()
                    for comp in _components4(a, src):
                        rows = [r for r, _ in comp]
                        cols = [c for _, c in comp]
                        metric = len(comp) if prop == 'size' else (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
                        if metric == value:
                            for r, c in comp:
                                out[r, c] = dst
                    return out
                if _match_pairs(train, fn):
                    yield _rule(
                        'search_component_recolor_diagnostic',
                        {'kind': 'component_recolor', 'src': src, 'dst': dst, 'prop': prop, 'value': value},
                        fn,
                        f'diagnostic train-fit component recolor {src}->{dst} by {prop}={value}; no safe connected-component exporter',
                        export_kind='diagnostic',
                    )


def _reflect_pos(r: int, c: int, h: int, w: int, axis: str) -> tuple[int, int] | None:
    if axis == 'horizontal':
        return h - 1 - r, c
    if axis == 'vertical':
        return r, w - 1 - c
    if axis == 'main_diag' and h == w:
        return c, r
    if axis == 'anti_diag' and h == w:
        return w - 1 - c, h - 1 - r
    return None


def _gen_symmetry_completion(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for axis in ('horizontal', 'vertical', 'main_diag', 'anti_diag'):
        for bg in range(10):
            for mode in ('fill_background', 'overwrite'):
                def fn(a, axis=axis, bg=bg, mode=mode):
                    out = a.copy()
                    h, w = a.shape
                    for r in range(h):
                        for c in range(w):
                            pos = _reflect_pos(r, c, h, w, axis)
                            if pos is None:
                                return out
                            rr, cc = pos
                            if a[rr, cc] == bg:
                                continue
                            if mode == 'overwrite' or out[r, c] == bg:
                                out[r, c] = a[rr, cc]
                    return out
                if _match_pairs(train, fn):
                    yield _rule(
                        'search_symmetry_completion_diagnostic',
                        {'kind': 'symmetry_completion', 'axis': axis, 'bg': bg, 'mode': mode},
                        fn,
                        f'diagnostic train-fit symmetry completion axis={axis}, bg={bg}, mode={mode}; no safe dynamic exporter',
                        export_kind='diagnostic',
                    )
                else:
                    yield None


def _nonzero_components(a: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros(a.shape, dtype=bool)
    comps = []
    rows, cols = np.where(a != 0)
    for r, c in zip(rows, cols):
        if seen[r, c]:
            continue
        comp = []
        q = deque([(int(r), int(c))])
        seen[r, c] = True
        while q:
            rr, cc = q.popleft()
            comp.append((rr, cc))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < a.shape[0] and 0 <= nc < a.shape[1] and not seen[nr, nc] and a[nr, nc] != 0:
                    seen[nr, nc] = True
                    q.append((nr, nc))
        comps.append(comp)
    return comps


def _selected_component(a: np.ndarray, color: int | None, rank: int):
    comps = _nonzero_components(a) if color is None else _components4(a, color)
    comps = sorted(comps, key=lambda comp: (-len(comp), min(r for r, _ in comp), min(c for _, c in comp)))
    return comps[rank] if rank < len(comps) else None


def _gen_object_copy_paste(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for color in [None, *range(1, 10)]:
        for rank in range(5):
            for dy in range(-15, 16):
                for dx in range(-15, 16):
                    if dy == 0 and dx == 0:
                        yield None
                        continue
                    def fn(a, color=color, rank=rank, dy=dy, dx=dx):
                        out = a.copy()
                        comp = _selected_component(a, color, rank)
                        if not comp:
                            return out
                        for r, c in comp:
                            rr, cc = r + dy, c + dx
                            if 0 <= rr < a.shape[0] and 0 <= cc < a.shape[1] and out[rr, cc] == 0:
                                out[rr, cc] = a[r, c]
                        return out
                    if _match_pairs(train, fn):
                        yield _rule(
                            'search_object_copy_paste_diagnostic',
                            {'kind': 'object_copy_paste', 'color': color, 'rank': rank, 'dy': dy, 'dx': dx},
                            fn,
                            f'diagnostic train-fit copy component color={color}, rank={rank}, dy={dy}, dx={dx}; no safe dynamic exporter',
                            export_kind='diagnostic',
                        )
                    else:
                        yield None


def _gravity_line(values: list[int], direction_positive: bool, color: int | None) -> list[int]:
    arr = list(values)
    if color is None:
        moving = [v for v in arr if v != 0]
        zeros = [0] * (len(arr) - len(moving))
        return zeros + moving if direction_positive else moving + zeros
    count = sum(1 for v in arr if v == color)
    base = [0 if v == color else v for v in arr]
    slots = [i for i, v in enumerate(base) if v == 0]
    for _ in range(count):
        if not slots:
            break
        idx = slots.pop(-1 if direction_positive else 0)
        base[idx] = color
    return base


def _gen_gravity(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for direction in ('down', 'up', 'left', 'right'):
        for color in [None, *range(1, 10)]:
            def fn(a, direction=direction, color=color):
                out = a.copy()
                h, w = a.shape
                if direction in {'down', 'up'}:
                    positive = direction == 'down'
                    for c in range(w):
                        out[:, c] = _gravity_line(list(a[:, c]), positive, color)
                else:
                    positive = direction == 'right'
                    for r in range(h):
                        out[r, :] = _gravity_line(list(a[r, :]), positive, color)
                return out
            if _match_pairs(train, fn):
                yield _rule(
                    'search_gravity_diagnostic',
                    {'kind': 'gravity', 'direction': direction, 'color': color},
                    fn,
                    f'diagnostic train-fit gravity direction={direction}, color={color}; no safe dynamic exporter',
                    export_kind='diagnostic',
                )
            else:
                yield None


def _zero_components(a: np.ndarray) -> list[list[tuple[int, int]]]:
    return _components4(a, 0)


def _gen_flood_fill_regions(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for fill_mode in ['boundary_uniform', *range(1, 10)]:
        for include_border in (False, True):
            def fn(a, fill_mode=fill_mode, include_border=include_border):
                out = a.copy()
                h, w = a.shape
                for comp in _zero_components(a):
                    touches = any(r in {0, h - 1} or c in {0, w - 1} for r, c in comp)
                    if touches and not include_border:
                        continue
                    boundary = set()
                    for r, c in comp:
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w and a[nr, nc] != 0:
                                boundary.add(int(a[nr, nc]))
                    if fill_mode == 'boundary_uniform':
                        if len(boundary) != 1:
                            continue
                        fill = next(iter(boundary))
                    else:
                        fill = int(fill_mode)
                    for r, c in comp:
                        out[r, c] = fill
                return out
            if _match_pairs(train, fn):
                yield _rule(
                    'search_flood_fill_regions_diagnostic',
                    {'kind': 'flood_fill_regions', 'fill_mode': fill_mode, 'include_border': include_border},
                    fn,
                    f'diagnostic train-fit flood fill fill_mode={fill_mode}, include_border={include_border}; no safe dynamic exporter',
                    export_kind='diagnostic',
                )
            else:
                yield None


def _gen_scale_repeat(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not train:
        return
    for k in (2, 3):
        for mode in ('scale', 'tile'):
            def fn(a, k=k, mode=mode):
                if mode == 'scale':
                    return np.kron(a, np.ones((k, k), dtype=int))
                return np.tile(a, (k, k))
            if _match_pairs(train, fn):
                yield _rule(
                    'search_scale_repeat_diagnostic',
                    {'kind': 'scale_repeat', 'k': k, 'mode': mode},
                    fn,
                    f'diagnostic train-fit scale/repeat mode={mode}, k={k}; export not selected yet',
                    export_kind='diagnostic',
                )
            else:
                yield None


def _object_patch(a: np.ndarray, comp: list[tuple[int, int]]) -> tuple[np.ndarray, int, int]:
    rows = [r for r, _ in comp]
    cols = [c for _, c in comp]
    r0, c0, r1, c1 = min(rows), min(cols), max(rows) + 1, max(cols) + 1
    patch = np.zeros((r1 - r0, c1 - c0), dtype=int)
    for r, c in comp:
        patch[r - r0, c - c0] = a[r, c]
    return patch, r1 - r0, c1 - c0


def _gen_object_sorting(task: dict) -> Iterable[Optional[RuleResult]]:
    train = _pairs(task, ('train',))
    if not _same_pair_shapes(train):
        return
    for key in ('size', 'color', 'row', 'col'):
        for reverse in (False, True):
            for layout in ('row', 'col'):
                def fn(a, key=key, reverse=reverse, layout=layout):
                    out = np.zeros_like(a)
                    comps = _nonzero_components(a)
                    def sort_key(comp):
                        vals = [int(a[r, c]) for r, c in comp if a[r, c] != 0]
                        rows = [r for r, _ in comp]
                        cols = [c for _, c in comp]
                        if key == 'size':
                            return len(comp)
                        if key == 'color':
                            return min(vals) if vals else 0
                        if key == 'row':
                            return min(rows)
                        return min(cols)
                    cursor_r = cursor_c = 0
                    for comp in sorted(comps, key=sort_key, reverse=reverse):
                        patch, ph, pw = _object_patch(a, comp)
                        if cursor_r + ph > a.shape[0] or cursor_c + pw > a.shape[1]:
                            return out
                        out[cursor_r:cursor_r + ph, cursor_c:cursor_c + pw] = np.maximum(out[cursor_r:cursor_r + ph, cursor_c:cursor_c + pw], patch)
                        if layout == 'row':
                            cursor_c += pw + 1
                        else:
                            cursor_r += ph + 1
                    return out
                if _match_pairs(train, fn):
                    yield _rule(
                        'search_object_sorting_diagnostic',
                        {'kind': 'object_sorting', 'key': key, 'reverse': reverse, 'layout': layout},
                        fn,
                        f'diagnostic train-fit object sorting key={key}, reverse={reverse}, layout={layout}; no safe dynamic exporter',
                        export_kind='diagnostic',
                    )
                else:
                    yield None


GENERATOR_FUNCS = {
    'existing': lambda task: (c for finder in FINDERS if (c := finder(task))),
    'local_recolor': _gen_local_recolor,
    'pattern3x3': _gen_pattern3x3,
    'crop_pad': _gen_crop_pad,
    'bbox_fill': _gen_bbox_fill,
    'line_extension': _gen_line_diagnostics,
    'component_recolor': _gen_component_diagnostics,
    'marker_stencil': lambda task: (),
    'symmetry_completion': _gen_symmetry_completion,
    'object_copy_paste': _gen_object_copy_paste,
    'gravity': _gen_gravity,
    'flood_fill_regions': _gen_flood_fill_regions,
    'scale_repeat': _gen_scale_repeat,
    'object_sorting': _gen_object_sorting,
}


def _candidate_stream(task: dict, max_candidates: int, families: Iterable[str], counts: Counter) -> Iterable[tuple[str, Optional[RuleResult]]]:
    for family in families:
        gen = GENERATOR_FUNCS.get(family)
        if gen is None:
            continue
        attempted = 0
        for candidate in gen(task):
            if attempted >= max_candidates:
                counts[f'budget_exhausted:{family}'] += 1
                break
            attempted += 1
            counts[f'candidates:{family}'] += 1
            counts['candidates_total'] += 1
            yield family, candidate


def _safe_export_and_validate(task: dict, candidate: RuleResult, out_path: Path) -> tuple[bool, int, str]:
    if candidate.export_kind not in EXPORTABLE_KINDS:
        return False, 0, f'diagnostic-only export_kind={candidate.export_kind}'
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / out_path.name
        try:
            _export(candidate, tmp)
            size, _nodes, _ops, banned = _onnx_stats(tmp)
            if banned:
                return False, size, f'banned ops: {banned}'
            if size > MAX_BYTES:
                return False, size, f'too large: {size}'
            if not _validate_runtime(task, tmp):
                return False, size, 'runtime validation failed'
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp, out_path)
            return True, size, candidate.reason or candidate.params.get('reason', '')
        except Exception as exc:
            return False, 0, f'export failed: {type(exc).__name__}: {exc}'


def _rebuild_zip(models_dir: Path, zip_path: Path) -> int:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(models_dir.glob('task*.onnx'))
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, arcname=path.name)
    return len(files)


def _validate_zip(zip_path: Path) -> tuple[bool, str]:
    if not zip_path.exists():
        return False, 'missing zip'
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    dupes = [name for name, count in Counter(names).items() if count > 1]
    if dupes:
        return False, f'duplicate names: {dupes[:5]}'
    for name in names:
        if not name.startswith('task') or not name.endswith('.onnx'):
            return False, f'unexpected file: {name}'
    return True, f'{len(names)} files'


def _report_fieldnames(rows: list[dict]) -> list[str]:
    base = [
        'task', 'file', 'rule', 'export_kind', 'size_bytes', 'nodes', 'ops',
        'status', 'reason', 'diagnostic_rule', 'why_not_exported',
        'nearest_failed_rule', 'first_failing_pair_index',
    ]
    extras = []
    for row in rows:
        for key in row:
            if key not in base and key not in extras:
                extras.append(key)
    return base + extras


def _read_report_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [dict(row) for row in csv.DictReader(f)]


def _write_report_rows_atomic(path: Path, rows: list[dict]) -> None:
    names = _report_fieldnames(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, '') for name in names})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _merge_new_to_main(new_rows: list[dict], main_zip: Path, report_path: Path) -> tuple[int, str]:
    if not new_rows:
        return 0, 'no new rows'
    main_zip.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, bytes] = {}
    if main_zip.exists():
        with zipfile.ZipFile(main_zip) as z:
            for name in z.namelist():
                if name.endswith('.onnx'):
                    merged[name] = z.read(name)
    for row in new_rows:
        src = Path(row.get('onnx_path', ''))
        if not src.exists():
            continue
        dst_name = f"{row['task_id']}.onnx"
        dst_path = main_zip.parent / dst_name
        if src.resolve() != dst_path.resolve():
            shutil.copy2(src, dst_path)
        merged[dst_name] = src.read_bytes()
    tmp_zip = main_zip.with_suffix(main_zip.suffix + f'.tmp.{os.getpid()}')
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(merged):
            z.writestr(name, merged[name])
    tmp_zip.replace(main_zip)

    report_rows = _read_report_rows(report_path)
    by_task = {row.get('task'): row for row in report_rows}
    for row in new_rows:
        onnx_path = Path(row.get('onnx_path', ''))
        size, nodes, ops, banned = _onnx_stats(onnx_path)
        if banned or size > MAX_BYTES:
            continue
        by_task[row['task_id']] = {
            **by_task.get(row['task_id'], {'task': row['task_id']}),
            'task': row['task_id'],
            'file': f"{row['task_id']}.onnx",
            'rule': row.get('rule', ''),
            'export_kind': 'spatial',
            'size_bytes': size,
            'nodes': nodes,
            'ops': ops,
            'status': 'ok',
            'reason': row.get('reason', ''),
            'diagnostic_rule': '',
            'why_not_exported': '',
            'nearest_failed_rule': '',
            'first_failing_pair_index': '',
        }
    ordered = [by_task[k] for k in sorted(by_task)]
    _write_report_rows_atomic(report_path, ordered)
    return len(new_rows), str(main_zip)


def run(args: argparse.Namespace) -> Counter:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    models_dir = out_dir / 'models'
    results_path = out_dir / 'auto_search_results.csv'
    zip_path = out_dir / 'submission.zip'
    logger = _setup_logger(out_dir)
    start = time.monotonic()
    deadline = start + args.time_limit_minutes * 60
    report_path = _best_report_path(Path(args.report))
    solved_from_report = _read_report_solved(report_path)
    state = RunState(out_dir, results_path, args.checkpoint_interval, logger)
    if not args.resume:
        state.rows = []
        state.completed = set()
        state.solved_count = 0
        state.latest_solved_onnx = ''
        state.flush()
    done = set(state.completed) if args.resume else set()
    counts = Counter()
    families = [f.strip() for f in args.families.split(',') if f.strip()] if args.families else list(ALL_FAMILIES)
    solved_ids: list[str] = []
    new_solved_ids: list[str] = []
    rediscovered_ids: list[str] = []
    new_solved_rows: list[dict] = []
    train_hit_examples: dict[str, list[str]] = {family: [] for family in families}
    logger.info('auto_search start data_dir=%s out_dir=%s resume=%s families=%s report=%s', data_dir, out_dir, args.resume, families, report_path)

    task_paths = list_task_files(data_dir)
    if args.task_ids:
        wanted = {f'task{x.zfill(3) if x.isdigit() else x.removeprefix("task")}' for x in args.task_ids.split(',')}
        task_paths = [p for p in task_paths if p.stem in wanted or p.stem.replace('task', '') in wanted]
    if args.task_limit:
        task_paths = task_paths[:args.task_limit]
    state.total_tasks = len(task_paths)

    current_task = ''
    current_family = ''
    try:
        for idx, path in enumerate(task_paths, 1):
            if time.monotonic() >= deadline:
                logger.info('global deadline reached')
                break
            task_id = path.stem
            current_task = task_id
            current_family = ''
            state.heartbeat(current_task, current_family, counts)
            if args.exclude_solved and task_id in solved_from_report:
                counts['already_solved'] += 1
                state.completed_tasks = idx
                state.heartbeat(current_task, current_family, counts)
                continue
            if task_id in done:
                counts['resumed_skip'] += 1
                state.completed_tasks = idx
                state.heartbeat(current_task, current_family, counts)
                continue
            task_start = time.monotonic()
            task_deadline = task_start + float(args.task_timeout_seconds or 0) if args.task_timeout_seconds else None
            best_reason = 'no candidate matched'
            solved = False
            beam_seen = 0
            try:
                task = load_task(path)
                for family, candidate in _candidate_stream(task, args.max_candidates_per_task, families, counts):
                    current_family = family
                    if task_deadline and time.monotonic() >= task_deadline:
                        raise TimeoutExpired(f'task timed out after {args.task_timeout_seconds:g}s')
                    if state.candidate_tick():
                        state.heartbeat(current_task, current_family, counts)
                    if candidate is None:
                        continue
                    counts[f'train_hits:{family}'] += 1
                    if len(train_hit_examples.setdefault(family, [])) < 5:
                        train_hit_examples[family].append(f'{task_id}:{candidate.name}')
                    state.heartbeat(current_task, current_family, counts)
                    if beam_seen >= args.beam_size:
                        counts['beam_pruned'] += 1
                        break
                    beam_seen += 1
                    onnx_path = models_dir / f'{task_id}.onnx'
                    with _timeout(args.candidate_timeout_seconds, f'{task_id}:{candidate.name}'):
                        ok, size, reason = _safe_export_and_validate(task, candidate, onnx_path)
                    best_reason = reason
                    if ok:
                        solved = True
                        solved_ids.append(task_id)
                        if task_id in solved_from_report:
                            rediscovered_ids.append(task_id)
                            counts[f'rediscovered:{family}'] += 1
                        else:
                            new_solved_ids.append(task_id)
                            counts[f'new_solves:{family}'] += 1
                        counts[f'full_hits:{family}'] += 1
                        counts[candidate.name] += 1
                        row = {
                            'task_id': task_id,
                            'solved': 'yes',
                            'family': family,
                            'rule': candidate.name,
                            'params': json.dumps(candidate.params, sort_keys=True),
                            'onnx_path': str(onnx_path),
                            'onnx_size': size,
                            'reason': reason,
                            'elapsed_seconds': f'{time.monotonic() - task_start:.3f}',
                        }
                        if task_id not in solved_from_report:
                            new_solved_rows.append(row)
                        state.add_row(row)
                        logger.info('solved task=%s rule=%s size=%s', task_id, candidate.name, size)
                        break
                    if candidate.export_kind not in EXPORTABLE_KINDS:
                        counts['diagnostic_only'] += 1
                        counts[f'reject:{reason}'] += 1
                    else:
                        counts[f'reject:{reason}'] += 1
                if not solved:
                    counts['unsolved'] += 1
                    state.add_row({
                        'task_id': task_id,
                        'solved': 'no',
                        'family': '',
                        'rule': '',
                        'params': '',
                        'onnx_path': '',
                        'onnx_size': '',
                        'reason': best_reason,
                        'elapsed_seconds': f'{time.monotonic() - task_start:.3f}',
                    })
            except TimeoutExpired as exc:
                counts['task_timeout'] += 1
                best_reason = str(exc)
                state.recent_errors.append(f'{task_id}: {best_reason}')
                logger.warning('timeout task=%s reason=%s', task_id, best_reason)
                state.add_row({
                    'task_id': task_id,
                    'solved': 'timeout',
                    'family': '',
                    'rule': '',
                    'params': '',
                    'onnx_path': '',
                    'onnx_size': '',
                    'reason': best_reason,
                    'elapsed_seconds': f'{time.monotonic() - task_start:.3f}',
                })
            except MemoryError as exc:
                counts['memory_error'] += 1
                reason = f'MemoryError: {exc}'
                state.recent_errors.append(f'{task_id}: {reason}')
                logger.exception('memory error task=%s', task_id)
                state.add_row({
                    'task_id': task_id,
                    'solved': 'error',
                    'family': '',
                    'rule': '',
                    'params': '',
                    'onnx_path': '',
                    'onnx_size': '',
                    'reason': reason,
                    'elapsed_seconds': f'{time.monotonic() - task_start:.3f}',
                })
            except Exception as exc:
                counts['task_error'] += 1
                reason = f'{type(exc).__name__}: {exc}'
                state.recent_errors.append(f'{task_id}: {reason}')
                logger.exception('task failed task=%s', task_id)
                state.add_row({
                    'task_id': task_id,
                    'solved': 'error',
                    'family': '',
                    'rule': '',
                    'params': '',
                    'onnx_path': '',
                    'onnx_size': '',
                    'reason': reason,
                    'elapsed_seconds': f'{time.monotonic() - task_start:.3f}',
                })
            finally:
                state.completed_tasks = idx
                state.flush()
                state.heartbeat(current_task, current_family, counts)
            if args.rebuild_every and idx % args.rebuild_every == 0:
                _rebuild_zip(models_dir, zip_path)
    except KeyboardInterrupt:
        counts['interrupted'] += 1
        logger.warning('interrupted by keyboard')
        state.recent_errors.append('KeyboardInterrupt: saved state cleanly')
        state.flush()
        state.heartbeat(current_task, current_family, counts)

    zip_count = _rebuild_zip(models_dir, zip_path)
    ok, msg = _validate_zip(zip_path)
    counts['zip_files'] = zip_count
    counts['zip_valid'] = int(ok)
    merge_msg = 'not requested'
    if args.merge_new_to_main:
        merged, merge_path = _merge_new_to_main(new_solved_rows, Path('submissions/submission.zip'), Path('submissions/report.csv'))
        merge_msg = f'merged {merged} new ONNX into {merge_path}'
        logger.info('merge_new_to_main %s', merge_msg)
    state.flush()
    state.heartbeat(current_task, current_family, counts)
    logger.info('auto_search finished zip=%s msg=%s counts=%s', zip_path, msg, dict(counts))
    print(f'auto zip: {zip_path} ({msg})')
    print(f'results: {results_path}')
    print('already solved rediscovered:', ', '.join(rediscovered_ids) or 'none')
    print('genuinely new solved:', ', '.join(new_solved_ids) or 'none')
    print('candidate counts per family:', ', '.join(f'{k.removeprefix("candidates:")}={v}' for k, v in counts.items() if k.startswith('candidates:')) or 'none')
    print('family leaderboard:')
    for family in families:
        print(
            f'  {family}: candidates={counts[f"candidates:{family}"]}, '
            f'train_hits={counts[f"train_hits:{family}"]}, '
            f'full_validation_hits={counts[f"full_hits:{family}"]}, '
            f'new_solves={counts[f"new_solves:{family}"]}'
        )
    top_train = [(family, counts[f'train_hits:{family}']) for family in families if counts[f'train_hits:{family}']]
    top_train.sort(key=lambda item: item[1], reverse=True)
    print('top train-hit families:')
    if top_train:
        for family, hits in top_train[:10]:
            print(f'  {family}: train_hits={hits}, examples={", ".join(train_hit_examples.get(family, [])) or "none"}')
    else:
        print('  none')
    print(f'total candidates tested: {counts["candidates_total"]}')
    print(f'merge_new_to_main: {merge_msg}')
    if args.min_candidates_debug and counts['candidates_total'] < args.min_candidates_debug:
        warning = f'WARNING: only {counts["candidates_total"]} candidates tested (< {args.min_candidates_debug})'
        print(warning)
        logger.warning(warning)
    print('top rejection reasons:', ', '.join(f'{k.removeprefix("reject:")}={v}' for k, v in counts.most_common() if k.startswith('reject:'))[:500] or 'none')
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--time-limit-minutes', type=float, default=360)
    ap.add_argument('--max-candidates-per-task', type=int, default=5000)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--out-dir', default='submissions/auto')
    ap.add_argument('--report', default='submissions/report.csv')
    ap.add_argument('--exclude-solved', type=_str_to_bool, default=True, help='Skip tasks already solved in --report.')
    ap.add_argument('--merge-new-to-main', action='store_true', help='Copy genuinely new solved ONNX into submissions/ and update main submission/report.')
    ap.add_argument('--rebuild-every', type=int, default=25)
    ap.add_argument('--task-limit', type=int, default=0)
    ap.add_argument('--task-ids', default='')
    ap.add_argument('--families', default='', help='Comma-separated families to run; default is all.')
    ap.add_argument('--beam-size', type=int, default=5000)
    ap.add_argument('--checkpoint-interval', type=int, default=100, help='Atomically flush results after this many tested candidates.')
    ap.add_argument('--task-timeout-seconds', type=float, default=0, help='Maximum seconds per task; 0 disables the task timeout.')
    ap.add_argument('--candidate-timeout-seconds', type=float, default=30, help='Maximum seconds per export/validation candidate; 0 disables the candidate timeout.')
    ap.add_argument('--min-candidates-debug', type=int, default=0, help='Warn if fewer candidates than this are tested.')
    counts = run(ap.parse_args())
    print('counts:', ', '.join(f'{k}={v}' for k, v in counts.most_common()))


if __name__ == '__main__':
    main()
