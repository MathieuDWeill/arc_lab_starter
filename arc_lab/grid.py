from __future__ import annotations
import numpy as np
from typing import List

Grid = List[List[int]]


def to_np(grid: Grid) -> np.ndarray:
    return np.asarray(grid, dtype=np.int64)


def same(a: Grid, b: Grid) -> bool:
    return np.array_equal(to_np(a), to_np(b))


def one_hot_30(grid: Grid) -> np.ndarray:
    """Convertit une grille ARC en tenseur [1,10,30,30]. Hors bord = zéro-hot."""
    x = np.zeros((1, 10, 30, 30), dtype=np.float32)
    arr = to_np(grid)
    h, w = arr.shape
    for r in range(min(h, 30)):
        for c in range(min(w, 30)):
            color = int(arr[r, c])
            if 0 <= color <= 9:
                x[0, color, r, c] = 1.0
    return x


def from_one_hot_30(x: np.ndarray) -> Grid:
    """Retour debug: prend argmax sur 10 canaux et renvoie 30x30."""
    y = np.asarray(x)
    if y.ndim == 4:
        y = y[0]
    return np.argmax(y, axis=0).astype(int).tolist()


def pretty(grid: Grid) -> str:
    symbols = '0123456789'
    return '\n'.join(' '.join(symbols[v] for v in row) for row in grid)
