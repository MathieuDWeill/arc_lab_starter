from __future__ import annotations
import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable
import numpy as np
from arc_lab.io import iter_pairs, list_task_files, load_task


def _report_overlay_tasks(report_path: Path) -> set[str]:
    if not report_path.exists():
        return set()
    tasks = set()
    with report_path.open() as f:
        for row in csv.DictReader(f):
            if row.get('nearest_failed_rule') == 'fixed_changed_pixel_overlay':
                tasks.add(row['task'])
    return tasks


def _palette(a: np.ndarray) -> tuple[int, ...]:
    return tuple(int(v) for v in sorted(np.unique(a)))


def _changed_stats(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, str]:
    counts = [int((a != b).sum()) for a, b in pairs]
    if not counts:
        return 0, ''
    return int(round(sum(counts) / len(counts))), f'{min(counts)}..{max(counts)}'


def _single_transition(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int | None, int | None]:
    transitions = set()
    for a, b in pairs:
        for src, dst in zip(a[a != b].tolist(), b[a != b].tolist()):
            transitions.add((int(src), int(dst)))
            if len(transitions) > 1:
                return None, None
    return next(iter(transitions), (None, None))


def _neighbor_counts(a: np.ndarray, color: int, diagonal: bool = True) -> np.ndarray:
    h, w = a.shape
    out = np.zeros((h, w), dtype=int)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diagonal:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for dr, dc in dirs:
        sr0, sr1 = max(0, -dr), min(h, h - dr)
        sc0, sc1 = max(0, -dc), min(w, w - dc)
        out[max(0, dr):max(0, dr) + (sr1 - sr0), max(0, dc):max(0, dc) + (sc1 - sc0)] += a[sr0:sr1, sc0:sc1] == color
    return out


def _matches_neighbor_recolor(pairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    src, dst = _single_transition(pairs)
    if src is None:
        return ''
    colors = sorted({c for a, _ in pairs for c in _palette(a)})
    for adj in colors:
        for diag_name, diagonal in (('8n', True), ('4n', False)):
            for threshold in range(1, 9 if diagonal else 5):
                ok = True
                for a, b in pairs:
                    pred = a.copy()
                    mask = (a == src) & (_neighbor_counts(a, adj, diagonal) >= threshold)
                    pred[mask] = dst
                    if not np.array_equal(pred, b):
                        ok = False
                        break
                if ok:
                    return f'{diag_name}:{src}->{dst}:adj={adj}:n>={threshold}'
    return ''


def _matches_marker_expansion(pairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    src, dst = _single_transition(pairs)
    if src != 0 or dst is None:
        return ''
    colors = sorted({c for a, _ in pairs for c in _palette(a) if c != 0})
    for marker in colors:
        for diagonal in (True, False):
            ok = True
            for a, b in pairs:
                mask = (a == 0) & (_neighbor_counts(a, marker, diagonal) > 0)
                pred = a.copy()
                pred[mask] = dst
                if not np.array_equal(pred, b):
                    ok = False
                    break
            if ok:
                return f'marker={marker}:fill={dst}:{"8n" if diagonal else "4n"}'
    return ''


def _matches_line_extension(pairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    src, dst = _single_transition(pairs)
    if src != 0 or dst is None:
        return ''
    row_ok = True
    col_ok = True
    for a, b in pairs:
        changed = a != b
        rows, cols = np.where(changed)
        for r, c in zip(rows, cols):
            row_ok &= bool((a[r, :] == dst).any())
            col_ok &= bool((a[:, c] == dst).any())
    if row_ok and not col_ok:
        return f'row_extend:fill={dst}'
    if col_ok and not row_ok:
        return f'col_extend:fill={dst}'
    if row_ok and col_ok:
        return f'row_col_extend:fill={dst}'
    return ''


def _kernel_signature(pairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    src, dst = _single_transition(pairs)
    if src is None:
        return 'multi_transition'
    contexts = Counter()
    for a, b in pairs[:20]:
        rows, cols = np.where(a != b)
        for r, c in zip(rows, cols):
            vals = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    vals.append(int(a[rr, cc]) if 0 <= rr < a.shape[0] and 0 <= cc < a.shape[1] else -1)
            contexts[tuple(vals)] += 1
    common = contexts.most_common(1)
    return f'{src}->{dst}:ctx={common[0][0] if common else ""}'


def _connected_behavior(pairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    src, dst = _single_transition(pairs)
    if src is None:
        return 'mixed_components'
    counts = []
    for a, b in pairs:
        changed = a != b
        counts.append(int(changed.sum()))
    if len(set(counts)) == 1:
        return f'constant_changed_count:{counts[0]}'
    return 'variable_changed_count'


def _classify(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[str, str, str, float]:
    marker = _matches_marker_expansion(pairs)
    if marker:
        return 'marker_expansion', 'dilation/neighborhood recolor', marker, 0.95
    neigh = _matches_neighbor_recolor(pairs)
    if neigh:
        return 'neighborhood_recolor', 'local convolution', neigh, 0.9
    line = _matches_line_extension(pairs)
    if line:
        return 'line_extension', 'line propagation', line, 0.75
    src, dst = _single_transition(pairs)
    if src is not None:
        return 'single_transition_overlay', 'local convolution candidate', _kernel_signature(pairs), 0.45
    return 'complex_overlay', 'global/component candidate', _kernel_signature(pairs), 0.25


def analyze(data_dir: Path, report_path: Path, out_path: Path) -> Counter[tuple[str, str]]:
    selected = _report_overlay_tasks(report_path)
    rows = []
    counts: Counter[tuple[str, str]] = Counter()
    for path in list_task_files(data_dir):
        task_id = path.stem
        if selected and task_id not in selected:
            continue
        task = load_task(path)
        pairs = [(np.asarray(pair['input']), np.asarray(pair['output'])) for pair in iter_pairs(task)]
        pairs = [(a, b) for a, b in pairs if a.shape == b.shape and np.any(a != b)]
        if not pairs:
            continue
        avg_changed, changed_range = _changed_stats(pairs)
        family, op, kernel, confidence = _classify(pairs)
        local_vs_global = 'local' if family in {'marker_expansion', 'neighborhood_recolor', 'single_transition_overlay'} else 'global'
        if family == 'line_extension':
            local_vs_global = 'global'
        geom = f'sizes={Counter(f"{a.shape[0]}x{a.shape[1]}" for a, _ in pairs).most_common(3)}'
        comp = _connected_behavior(pairs)
        counts[(family, op)] += 1
        rows.append({
            'task_id': task_id,
            'family': family,
            'likely_operator': op,
            'changed_pixel_count': f'avg={avg_changed};range={changed_range}',
            'local_vs_global': local_vs_global,
            'confidence': f'{confidence:.2f}',
            'geometric_pattern': geom,
            'adjacency_pattern': kernel,
            'connected_component_behavior': comp,
            'line_extension_behavior': _matches_line_extension(pairs),
            'neighborhood_kernel_signature': _kernel_signature(pairs),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'task_id', 'family', 'likely_operator', 'changed_pixel_count',
            'local_vs_global', 'confidence', 'geometric_pattern',
            'adjacency_pattern', 'connected_component_behavior',
            'line_extension_behavior', 'neighborhood_kernel_signature',
        ])
        writer.writeheader()
        writer.writerows(rows)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--report', default='submissions/report.csv')
    ap.add_argument('--out', default='submissions/overlay_families.csv')
    args = ap.parse_args()
    counts = analyze(Path(args.data_dir), Path(args.report), Path(args.out))
    print(f'Wrote {args.out}')
    for (family, op), count in counts.most_common(20):
        print(f'{count:3d} {family} [{op}]')


if __name__ == '__main__':
    main()
