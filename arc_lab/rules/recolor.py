from __future__ import annotations
from typing import Dict, Optional
from arc_lab.io import Task, iter_pairs, Grid
from arc_lab.rules.base import RuleResult, validate_rule


def _apply_map(grid: Grid, color_map: Dict[int, int]) -> Grid:
    return [[color_map.get(int(v), int(v)) for v in row] for row in grid]


def find_global_recolor(task: Task) -> Optional[RuleResult]:
    """Trouve une règle pixel-par-pixel: couleur entrée -> couleur sortie.
    Même taille obligatoire. Ex: bleu devient rouge partout.
    """
    cmap: Dict[int, int] = {}
    for pair in iter_pairs(task):
        inp, out = pair['input'], pair['output']
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
        for r, row in enumerate(inp):
            for c, v in enumerate(row):
                a, b = int(v), int(out[r][c])
                if a in cmap and cmap[a] != b:
                    return None
                cmap[a] = b
    full = {i: cmap.get(i, i) for i in range(10)}
    name = 'identity' if all(full[i] == i for i in range(10)) else 'global_recolor'
    changed = ','.join(f'{a}->{b}' for a, b in full.items() if a != b) or 'identity'
    res = RuleResult(
        name=name,
        params={'color_map': full},
        predict=lambda g: _apply_map(g, full),
        export_kind='conv1x1_recolor',
        reason=f'consistent global color map: {changed}',
    )
    return res if validate_rule(task, res) else None
