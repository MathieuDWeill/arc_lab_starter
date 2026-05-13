from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Tuple
import numpy as np
from arc_lab.io import iter_pairs, list_task_files, load_task


Box = Tuple[int, int, int, int]


def _task_id(path: Path) -> str:
    return path.stem


def _read_unsolved(report_path: Path) -> set[str]:
    if not report_path.exists():
        return set()
    with report_path.open() as f:
        rows = csv.DictReader(f)
        result = set()
        for row in rows:
            status = (row.get('status') or '').lower()
            task = row.get('task') or ''
            if status in {'unsolved', 'skipped'} and task:
                result.add(task)
        return result


def _shape(a: np.ndarray) -> str:
    return f'{a.shape[0]}x{a.shape[1]}'


def _palette(a: np.ndarray) -> tuple[int, ...]:
    return tuple(int(v) for v in sorted(np.unique(a)))


def _palette_summary(inp: np.ndarray, out: np.ndarray) -> str:
    cin = set(_palette(inp))
    cout = set(_palette(out))
    added = sorted(cout - cin)
    removed = sorted(cin - cout)
    kept = sorted(cin & cout)
    if not added and not removed:
        return f'same:{len(kept)}'
    return f'kept:{len(kept)} added:{added or "-"} removed:{removed or "-"}'


def _find_crop(inp: np.ndarray, out: np.ndarray) -> Optional[Tuple[int, int]]:
    ih, iw = inp.shape
    oh, ow = out.shape
    if oh > ih or ow > iw:
        return None
    for r in range(ih - oh + 1):
        for c in range(iw - ow + 1):
            if np.array_equal(inp[r:r + oh, c:c + ow], out):
                return r, c
    return None


def _background(a: np.ndarray) -> int:
    vals, counts = np.unique(a, return_counts=True)
    return int(vals[np.argmax(counts)])


def _bbox(a: np.ndarray, bg: int) -> Optional[Box]:
    rows, cols = np.where(a != bg)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _one_object_move(inp: np.ndarray, out: np.ndarray) -> Optional[str]:
    if inp.shape != out.shape:
        return None
    bg = _background(inp)
    if _background(out) != bg:
        return None
    ib = _bbox(inp, bg)
    ob = _bbox(out, bg)
    if ib is None or ob is None:
        return None
    ir0, ic0, ir1, ic1 = ib
    or0, oc0, or1, oc1 = ob
    if (ir1 - ir0, ic1 - ic0) != (or1 - or0, oc1 - oc0):
        return None
    patch = inp[ir0:ir1, ic0:ic1]
    if not np.array_equal(patch, out[or0:or1, oc0:oc1]):
        return None
    rebuilt = np.full_like(inp, bg)
    rebuilt[or0:or1, oc0:oc1] = patch
    if not np.array_equal(rebuilt, out):
        return None
    return f'dy={or0-ir0},dx={oc0-ic0},box={ir1-ir0}x{ic1-ic0},bg={bg}'


def _pair_features(inp: np.ndarray, out: np.ndarray) -> dict[str, str]:
    crop = _find_crop(inp, out)
    move = _one_object_move(inp, out)
    size_change = f'{_shape(inp)}->{_shape(out)}'
    palette_change = _palette_summary(inp, out)
    flags = []
    if inp.shape == out.shape:
        flags.append('same_size')
    else:
        flags.append('resize')
    if set(_palette(out)).issubset(set(_palette(inp))):
        flags.append('out_palette_subset')
    else:
        flags.append('new_colors')
    if crop is not None:
        flags.append(f'crop@{crop[0]},{crop[1]}')
    if move is not None:
        flags.append(f'object_move:{move}')
    if out.shape[0] >= inp.shape[0] and out.shape[1] >= inp.shape[1]:
        tile = np.tile(inp, ((out.shape[0] + inp.shape[0] - 1) // inp.shape[0], (out.shape[1] + inp.shape[1] - 1) // inp.shape[1]))[:out.shape[0], :out.shape[1]]
        if np.array_equal(tile, out):
            flags.append('tile_input')
    return {
        'size_change': size_change,
        'palette_change': palette_change,
        'crop': 'yes' if crop is not None else 'no',
        'object_move': move or '',
        'flags': '|'.join(flags),
    }


def _likely_rule(feature_counts: Counter[str], flags_counts: Counter[str]) -> str:
    flags = set()
    for key in flags_counts:
        flags.update(key.split('|'))
    if any(f.startswith('object_move:') for f in flags):
        return 'translate detected object to fixed position'
    if any(f.startswith('crop@') for f in flags):
        return 'crop/subset extraction'
    if 'tile_input' in flags:
        return 'simple tiling/repetition'
    if 'resize' in flags and 'out_palette_subset' in flags:
        return 'crop/pad/scale-like resize'
    if 'same_size' in flags and 'new_colors' in flags:
        return 'draw/fill/recolor overlay'
    if 'same_size' in flags:
        return 'same-size geometric or object edit'
    return 'mixed/unknown'


def _signature(pair_features: list[dict[str, str]]) -> tuple[str, str, str, str]:
    size_counts = Counter(f['size_change'] for f in pair_features)
    palette_counts = Counter(f['palette_change'] for f in pair_features)
    flag_counts = Counter(f['flags'] for f in pair_features)
    crop_count = sum(1 for f in pair_features if f['crop'] == 'yes')
    move_count = sum(1 for f in pair_features if f['object_move'])
    size_sig = ';'.join(f'{k}:{v}' for k, v in sorted(size_counts.items()))
    palette_sig = ';'.join(f'{k}:{v}' for k, v in sorted(palette_counts.items()))
    flag_sig = ';'.join(f'{k}:{v}' for k, v in sorted(flag_counts.items()))
    signature = f'sizes[{size_sig}] palettes[{palette_sig}] flags[{flag_sig}] crop_pairs={crop_count}/{len(pair_features)} move_pairs={move_count}/{len(pair_features)}'
    return signature, size_sig, palette_sig, _likely_rule(size_counts, flag_counts)


def analyze(data_dir: Path, report_paths: Iterable[Path], out_path: Path) -> Counter[str]:
    unsolved: set[str] = set()
    for report_path in report_paths:
        unsolved.update(_read_unsolved(report_path))
    if not unsolved:
        unsolved = {_task_id(path) for path in list_task_files(data_dir)}

    rows = []
    signature_counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for path in list_task_files(data_dir):
        task_id = _task_id(path)
        if task_id not in unsolved:
            continue
        task = load_task(path)
        features = []
        for pair in iter_pairs(task):
            features.append(_pair_features(np.asarray(pair['input']), np.asarray(pair['output'])))
        if not features:
            continue
        signature, sizes, colors, likely = _signature(features)
        signature_counts[signature] += 1
        if len(examples[signature]) < 5:
            examples[signature].append(task_id)
        rows.append({
            'task_id': task_id,
            'sizes': sizes,
            'colors': colors,
            'signature': signature,
            'likely_rule': likely,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['task_id', 'sizes', 'colors', 'signature', 'likely_rule'])
        writer.writeheader()
        writer.writerows(rows)
    return signature_counts, examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--report', default='submissions/report.csv')
    ap.add_argument('--scan-report', default='submissions/scan_report.csv')
    ap.add_argument('--out', default='submissions/unsolved_clusters.csv')
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()

    counts, examples = analyze(
        Path(args.data_dir),
        [Path(args.report), Path(args.scan_report)],
        Path(args.out),
    )
    print(f'Wrote {args.out}')
    print(f'Top {args.top} signatures:')
    for i, (signature, count) in enumerate(counts.most_common(args.top), 1):
        sample = ','.join(examples[signature])
        print(f'{i:02d}. {count:3d}  {signature}  examples={sample}')


if __name__ == '__main__':
    main()
