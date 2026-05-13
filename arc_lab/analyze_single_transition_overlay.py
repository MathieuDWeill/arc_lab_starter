from __future__ import annotations
import argparse
import csv
from collections import Counter, deque
from pathlib import Path
import numpy as np
from arc_lab.io import iter_pairs, load_task


def _single_transition(pairs):
    transitions = set()
    for a, b in pairs:
        for src, dst in zip(a[a != b].tolist(), b[a != b].tolist()):
            transitions.add((int(src), int(dst)))
            if len(transitions) > 1:
                return None
    return next(iter(transitions), None)


def _neighbors(a, color, diagonal=True):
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


def _bbox(mask):
    rows, cols = np.where(mask)
    if rows.size == 0:
        return None
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _components(mask):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    sizes = []
    for sr, sc in zip(*np.where(mask)):
        if seen[sr, sc]:
            continue
        q = deque([(int(sr), int(sc))])
        seen[sr, sc] = True
        size = 0
        while q:
            r, c = q.popleft()
            size += 1
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    q.append((nr, nc))
        sizes.append(size)
    return sorted(sizes)


def _shape_kind(mask):
    count = int(mask.sum())
    if count == 0:
        return 'none'
    rows, cols = np.where(mask)
    if len(set(rows.tolist())) == 1:
        return 'horizontal_line'
    if len(set(cols.tolist())) == 1:
        return 'vertical_line'
    box = _bbox(mask)
    if box:
        r0, c0, r1, c1 = box
        bh, bw = r1 - r0, c1 - c0
        sub = mask[r0:r1, c0:c1]
        if count == bh * bw:
            return 'filled_rectangle'
        border = np.zeros_like(sub)
        border[0, :] = border[-1, :] = True
        border[:, 0] = border[:, -1] = True
        if sub.shape[0] > 1 and sub.shape[1] > 1 and np.array_equal(sub, border):
            return 'rectangle_border'
        if count <= 4 and all((r in (r0, r1 - 1) and c in (c0, c1 - 1)) for r, c in zip(rows, cols)):
            return 'corners'
    return 'irregular'


def _conv_rule(pairs, src, dst):
    colors = sorted({int(v) for a, _ in pairs for v in np.unique(a)})
    for marker in colors:
        for diag in (False, True):
            max_n = 4 if not diag else 8
            for op in ('>=', '=='):
                for threshold in range(1, max_n + 1):
                    ok = True
                    for a, b in pairs:
                        n = _neighbors(a, marker, diagonal=diag)
                        if op == '>=':
                            mask = (a == src) & (n >= threshold)
                        else:
                            mask = (a == src) & (n == threshold)
                        pred = a.copy()
                        pred[mask] = dst
                        if not np.array_equal(pred, b):
                            ok = False
                            break
                    if ok:
                        return f'{"8n" if diag else "4n"}:{src}->{dst}:marker={marker}:n{op}{threshold}'
    return ''


def _bbox_relation(a, changed):
    bg = int(np.bincount(a.reshape(-1), minlength=10).argmax())
    box = _bbox(a != bg)
    if not box:
        return 'no_object_bbox'
    r0, c0, r1, c1 = box
    inside = np.zeros_like(changed, dtype=bool)
    inside[r0:r1, c0:c1] = True
    if np.all(changed <= inside):
        return 'inside_nonbg_bbox'
    if not np.any(changed & inside):
        return 'outside_nonbg_bbox'
    return 'mixed_bbox'


def analyze_task(task_id, data_dir):
    task = load_task(data_dir / f'{task_id}.json')
    pairs = [(np.asarray(p['input']), np.asarray(p['output'])) for p in iter_pairs(task)]
    pairs = [(a, b) for a, b in pairs if a.shape == b.shape and np.any(a != b)]
    trans = _single_transition(pairs)
    if not pairs or trans is None:
        return None
    src, dst = trans
    shapes = Counter()
    bbox = Counter()
    comps = []
    counts = []
    for a, b in pairs:
        changed = a != b
        shapes[_shape_kind(changed)] += 1
        bbox[_bbox_relation(a, changed)] += 1
        comps.extend(_components(changed))
        counts.append(int(changed.sum()))
    conv = _conv_rule(pairs, src, dst)
    family = 'conv_recolor' if conv else shapes.most_common(1)[0][0]
    if not conv and bbox.most_common(1)[0][0].startswith('inside'):
        family = 'bbox_inside_overlay'
    if not conv and bbox.most_common(1)[0][0].startswith('outside'):
        family = 'bbox_outside_overlay'
    confidence = 0.9 if conv else 0.55 if shapes.most_common(1)[0][1] == len(pairs) else 0.35
    return {
        'task_id': task_id,
        'source_to_target': f'{src}->{dst}',
        'adjacent_marker_rule': conv,
        'bbox_relation': bbox.most_common(1)[0][0],
        'geometric_pattern': shapes.most_common(1)[0][0],
        'connected_components': f'avg_components={len(comps)/len(pairs):.2f};sizes={Counter(comps).most_common(5)}',
        'local_convolution_expressible': 'yes' if conv else 'no',
        'family': family,
        'confidence': f'{confidence:.2f}',
        'changed_count': f'avg={sum(counts)/len(counts):.1f};range={min(counts)}..{max(counts)}',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--overlay-families', default='submissions/overlay_families.csv')
    ap.add_argument('--out', default='submissions/single_transition_overlay_analysis.csv')
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    with open(args.overlay_families) as f:
        ids = [r['task_id'] for r in csv.DictReader(f) if r['family'] == 'single_transition_overlay']
    rows = [r for tid in ids if (r := analyze_task(tid, data_dir))]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        fields = ['task_id', 'source_to_target', 'adjacent_marker_rule', 'bbox_relation', 'geometric_pattern', 'connected_components', 'local_convolution_expressible', 'family', 'confidence', 'changed_count']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {out}')
    print('Families:')
    for k, v in Counter(r['family'] for r in rows).most_common(20):
        print(f'{v:3d} {k}')
    print('Conv rules:')
    for k, v in Counter(r['adjacent_marker_rule'] for r in rows if r['adjacent_marker_rule']).most_common(20):
        print(f'{v:3d} {k}')


if __name__ == '__main__':
    main()
