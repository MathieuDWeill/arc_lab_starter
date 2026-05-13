from __future__ import annotations
from typing import Callable, Iterable, Optional
import numpy as np
from arc_lab.io import Task, iter_pairs
from arc_lab.rules.base import RuleResult

EXPORTABLE_KINDS = {'conv1x1_recolor', 'spatial'}


def first_failing_pair(task: Task, result: RuleResult) -> Optional[int]:
    for idx, pair in enumerate(iter_pairs(task)):
        if result.predict(pair['input']) != pair['output']:
            return idx
    return None


def select_candidates(task: Task, finders: Iterable[Callable[[Task], Optional[RuleResult]]]) -> tuple[Optional[RuleResult], Optional[RuleResult]]:
    exportable = None
    diagnostic = None
    for finder in finders:
        candidate = finder(task)
        if not candidate:
            continue
        if candidate.export_kind in EXPORTABLE_KINDS and exportable is None:
            exportable = candidate
            break
        if diagnostic is None:
            diagnostic = candidate
    return exportable, diagnostic


def nearest_failed_rule(task: Task) -> tuple[str, str]:
    pairs = list(iter_pairs(task))
    if not pairs:
        return '', ''
    first_in = np.asarray(pairs[0]['input'])
    first_out = np.asarray(pairs[0]['output'])
    if first_in.shape != first_out.shape:
        return '', ''
    changed = first_in != first_out
    if not changed.any():
        return '', ''
    set_values = first_out.copy()

    def apply_fixed_mask(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        if out.shape != set_values.shape:
            return out
        out[changed] = set_values[changed]
        return out

    for idx, pair in enumerate(pairs):
        pred = apply_fixed_mask(np.asarray(pair['input']))
        if not np.array_equal(pred, np.asarray(pair['output'])):
            return 'fixed_changed_pixel_overlay', str(idx)
    return 'fixed_changed_pixel_overlay', ''
