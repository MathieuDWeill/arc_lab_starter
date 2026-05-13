from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

Grid = List[List[int]]
Pair = Dict[str, Grid]
Task = Dict[str, List[Pair]]


def load_task(path: str | Path) -> Task:
    with open(path, 'r') as f:
        return json.load(f)


def iter_pairs(task: Task, parts=('train','test','arc-gen')) -> Iterable[Pair]:
    for part in parts:
        for pair in task.get(part, []):
            yield pair


def task_id_from_path(path: str | Path) -> str:
    return Path(path).stem.replace('task', '')


def list_task_files(data_dir: str | Path):
    return sorted(Path(data_dir).glob('task*.json'))


def grid_shape(g: Grid) -> Tuple[int, int]:
    return len(g), len(g[0]) if g else 0
