from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _init(name: str, values: Iterable[int] | np.ndarray, dtype=np.int64):
    return numpy_helper.from_array(np.asarray(values, dtype=dtype), name=name)


def _slice_node(src: str, dst: str, starts: list[int], ends: list[int], axes: list[int]) -> tuple[Any, list[Any]]:
    names = [f'{dst}s', f'{dst}e', f'{dst}a', f'{dst}t']
    node = helper.make_node('Slice', [src, *names], [dst])
    inits = [
        _init(names[0], starts),
        _init(names[1], ends),
        _init(names[2], axes),
        _init(names[3], [1] * len(axes)),
    ]
    return node, inits


def _gather_node(src: str, dst: str, axis: int, idx: np.ndarray) -> tuple[Any, Any]:
    name = f'{dst}i'
    return helper.make_node('Gather', [src, name], [dst], axis=axis), _init(name, idx)


def _pad_to_30(src: str, out_h: int, out_w: int) -> tuple[Any, list[Any]]:
    pads = [0, 0, 0, 0, 0, 0, 30 - out_h, 30 - out_w]
    node = helper.make_node('Pad', [src, 'p', 'v'], ['output'], mode='constant')
    return node, [_init('p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='v')]


def _shift_fill_mask(h: int, w: int, dy: int, dx: int, moved_h: int, moved_w: int) -> np.ndarray:
    mask = np.zeros((1, 10, 30, 30), dtype=np.float32)
    active = np.zeros((h, w), dtype=bool)
    dr0, dc0 = max(0, dy), max(0, dx)
    if moved_h > 0 and moved_w > 0:
        active[dr0:dr0 + moved_h, dc0:dc0 + moved_w] = True
    mask[0, 0, :h, :w] = (~active).astype(np.float32)
    return mask


def _pad_fill_mask(h: int, w: int, out_h: int, out_w: int, r0: int, c0: int, bg: int) -> np.ndarray:
    mask = np.zeros((1, 10, 30, 30), dtype=np.float32)
    active = np.ones((out_h, out_w), dtype=bool)
    active[r0:r0 + h, c0:c0 + w] = False
    mask[0, bg, :out_h, :out_w] = active.astype(np.float32)
    return mask


def _bg_mask(h: int, w: int, r0: int, c0: int, oh: int, ow: int, bg: int) -> np.ndarray:
    mask = np.zeros((1, 10, 30, 30), dtype=np.float32)
    active = np.ones((h, w), dtype=bool)
    active[r0:r0 + oh, c0:c0 + ow] = False
    mask[0, bg, :h, :w] = active.astype(np.float32)
    return mask


def _overlay_constants(h: int, w: int, set_grid: list[list[int]], set_mask: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    keep = np.zeros((1, 10, 30, 30), dtype=np.float32)
    keep[:, :, :h, :w] = 1.0
    add = np.zeros((1, 10, 30, 30), dtype=np.float32)
    colors = np.asarray(set_grid, dtype=int)
    mask = np.asarray(set_mask, dtype=bool)
    for r, c in zip(*np.where(mask)):
        keep[0, :, r, c] = 0.0
        add[0, int(colors[r, c]), r, c] = 1.0
    return keep, add


def _channel_delta(src: int, dst: int) -> np.ndarray:
    v = np.zeros((1, 10, 1, 1), dtype=np.float32)
    v[0, src, 0, 0] = -1.0
    v[0, dst, 0, 0] = 1.0
    return v


def _compose_delta(nodes: list[Any], inits: list[Any], mask: str, src: int, dst: int) -> None:
    inits.append(numpy_helper.from_array(_channel_delta(src, dst), name='d'))
    nodes.append(helper.make_node('Mul', [mask, 'd'], ['z']))
    nodes.append(helper.make_node('Add', ['input', 'z'], ['output']))


def _dynamic_nonzero_bbox_mask(nodes: list[Any], inits: list[Any], dst: str) -> None:
    n, i = _slice_node('input', 'bbnzch', [0, 1, 0, 0], [1, 10, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    inits.append(_init('bbaxc', [1]))
    nodes.append(helper.make_node('ReduceSum', ['bbnzch', 'bbaxc'], ['bbnzsum'], keepdims=0))
    _greater_zero(nodes, inits, 'bbnzsum', 'bbnz', 0.0)
    inits.append(_init('bbaxcols', [2]))
    nodes.append(helper.make_node('ReduceSum', ['bbnz', 'bbaxcols'], ['bbrowsum'], keepdims=0))
    inits.append(_init('bbaxrows', [1]))
    nodes.append(helper.make_node('ReduceSum', ['bbnz', 'bbaxrows'], ['bbcolsum'], keepdims=0))
    _greater_zero(nodes, inits, 'bbrowsum', 'bbrowany', 0.0)
    _greater_zero(nodes, inits, 'bbcolsum', 'bbcolany', 0.0)
    lower = np.tril(np.ones((30, 30), dtype=np.float32))
    upper = np.triu(np.ones((30, 30), dtype=np.float32))
    inits.append(numpy_helper.from_array(lower, name='bblow'))
    inits.append(numpy_helper.from_array(upper, name='bbup'))
    nodes.append(helper.make_node('MatMul', ['bbrowany', 'bblow'], ['bbrpre']))
    nodes.append(helper.make_node('MatMul', ['bbrowany', 'bbup'], ['bbrsuf']))
    nodes.append(helper.make_node('MatMul', ['bbcolany', 'bblow'], ['bbcpre']))
    nodes.append(helper.make_node('MatMul', ['bbcolany', 'bbup'], ['bbcsuf']))
    nodes.append(helper.make_node('Mul', ['bbrpre', 'bbrsuf'], ['bbrboth']))
    nodes.append(helper.make_node('Mul', ['bbcpre', 'bbcsuf'], ['bbcboth']))
    _greater_zero(nodes, inits, 'bbrboth', 'bbrowinside', 0.0)
    _greater_zero(nodes, inits, 'bbcboth', 'bbcolinside', 0.0)
    inits.append(_init('bbrowshape', [1, 1, 30, 1]))
    nodes.append(helper.make_node('Reshape', ['bbrowinside', 'bbrowshape'], ['bbrow4']))
    inits.append(_init('bbcolshape', [1, 1, 1, 30]))
    nodes.append(helper.make_node('Reshape', ['bbcolinside', 'bbcolshape'], ['bbcol4']))
    nodes.append(helper.make_node('Mul', ['bbrow4', 'bbcol4'], [dst]))


def _active_border_zero_mask(nodes: list[Any], inits: list[Any], dst: str) -> None:
    inits.append(_init('ffact', [1]))
    nodes.append(helper.make_node('ReduceSum', ['input', 'ffact'], ['ffactsum'], keepdims=1))
    _greater_zero(nodes, inits, 'ffactsum', 'ffactive', 0.0)
    _slice_channel(nodes, inits, 0, 'ffzero')
    inits.append(_init('ffaxcols', [3]))
    nodes.append(helper.make_node('ReduceSum', ['ffactive', 'ffaxcols'], ['ffrs'], keepdims=0))
    inits.append(_init('ffaxrows', [2]))
    nodes.append(helper.make_node('ReduceSum', ['ffactive', 'ffaxrows'], ['ffcs'], keepdims=0))
    _greater_zero(nodes, inits, 'ffrs', 'ffra', 0.0)
    _greater_zero(nodes, inits, 'ffcs', 'ffca', 0.0)
    shift_next = np.zeros((30, 30), dtype=np.float32)
    for i in range(29):
        shift_next[i + 1, i] = 1.0
    inits.append(numpy_helper.from_array(shift_next, name='ffnextm'))
    nodes.append(helper.make_node('MatMul', ['ffra', 'ffnextm'], ['ffrnext']))
    nodes.append(helper.make_node('MatMul', ['ffca', 'ffnextm'], ['ffcnext']))
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name='ffone'))
    nodes.append(helper.make_node('Sub', ['ffone', 'ffrnext'], ['ffrnnot']))
    nodes.append(helper.make_node('Sub', ['ffone', 'ffcnext'], ['ffcnnot']))
    nodes.append(helper.make_node('Mul', ['ffra', 'ffrnnot'], ['fflastrow']))
    nodes.append(helper.make_node('Mul', ['ffca', 'ffcnnot'], ['fflastcol']))
    inits.append(_init('ffrshape', [1, 1, 30, 1]))
    nodes.append(helper.make_node('Reshape', ['fflastrow', 'ffrshape'], ['fflr4']))
    inits.append(_init('ffcshape', [1, 1, 1, 30]))
    nodes.append(helper.make_node('Reshape', ['fflastcol', 'ffcshape'], ['fflc4']))
    border = np.zeros((1, 1, 30, 30), dtype=np.float32)
    border[:, :, 0, :] = 1.0
    border[:, :, :, 0] = 1.0
    inits.append(numpy_helper.from_array(border, name='fftl'))
    nodes.append(helper.make_node('Add', ['fftl', 'fflr4'], ['ffb1']))
    nodes.append(helper.make_node('Add', ['ffb1', 'fflc4'], ['ffb2']))
    _greater_zero(nodes, inits, 'ffb2', 'ffborder', 0.0)
    nodes.append(helper.make_node('Mul', ['ffzero', 'ffborder'], [dst]))


def _flood_fill_mask(nodes: list[Any], inits: list[Any], dst: str, iterations: int = 60) -> None:
    _active_border_zero_mask(nodes, inits, 'ffout0')
    _slice_channel(nodes, inits, 0, 'ffzero2')
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1, 1] = 1.0
    kernel[0, 0, 0, 1] = 1.0
    kernel[0, 0, 2, 1] = 1.0
    kernel[0, 0, 1, 0] = 1.0
    kernel[0, 0, 1, 2] = 1.0
    inits.append(numpy_helper.from_array(kernel, name='ffkw'))
    cur = 'ffout0'
    for idx in range(iterations):
        nodes.append(helper.make_node('Conv', [cur, 'ffkw'], [f'ffc{idx}'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        _greater_zero(nodes, inits, f'ffc{idx}', f'ffg{idx}', 0.0)
        nodes.append(helper.make_node('Mul', [f'ffg{idx}', 'ffzero2'], [f'ffout{idx + 1}']))
        cur = f'ffout{idx + 1}'
    nodes.append(helper.make_node('Sub', ['ffzero2', cur], ['ffholesraw']))
    _greater_zero(nodes, inits, 'ffholesraw', dst, 0.5)


def _less_than(nodes: list[Any], inits: list[Any], src: str, dst: str, threshold: float) -> None:
    inits.append(numpy_helper.from_array(np.asarray(threshold, dtype=np.float32), name=f'{dst}t'))
    nodes.append(helper.make_node('Less', [src, f'{dst}t'], [f'{dst}b']))
    nodes.append(helper.make_node('Cast', [f'{dst}b'], [dst], to=TensorProto.FLOAT))


def _sum_nodes(nodes: list[Any], names: list[str], dst: str) -> None:
    if not names:
        raise ValueError('empty sum')
    cur = names[0]
    for idx, name in enumerate(names[1:], 1):
        out = dst if idx == len(names) - 1 else f'{dst}{idx}'
        nodes.append(helper.make_node('Add', [cur, name], [out]))
        cur = out
    if len(names) == 1:
        nodes.append(helper.make_node('Identity', [cur], [dst]))


def _gravity_compact_subgraph_prefixed(nodes: list[Any], inits: list[Any], src: str, h: int, w: int, direction: str, prefix: str, color: int | None = None) -> str:
    """Gravity compact on a specific source tensor with unique prefix for all names."""
    p = prefix
    n, i = _slice_node(src, f'{p}x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    if color is None:
        n, i = _slice_node(f'{p}x', f'{p}nzch', [0, 1, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        inits.append(_init(f'{p}axc', [1]))
        nodes.append(helper.make_node('ReduceSum', [f'{p}nzch', f'{p}axc'], [f'{p}as'], keepdims=1))
        _greater_zero(nodes, inits, f'{p}as', f'{p}a', 0.0)
    else:
        n, i = _slice_node(src, f'{p}ac_raw', [0, color, 0, 0], [1, color + 1, 30, 30], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        _greater_zero(nodes, inits, f'{p}ac_raw', f'{p}a', 0.0)
    nodes.append(helper.make_node('Transpose', [f'{p}a'], [f'{p}atr'], perm=[0, 1, 3, 2]))
    mat = np.triu(np.ones((h, h), dtype=np.float32)) if direction == 'up' else np.tril(np.ones((h, h), dtype=np.float32))
    inits.append(numpy_helper.from_array(mat, name=f'{p}mat'))
    nodes.append(helper.make_node('MatMul', [f'{p}atr', f'{p}mat'], [f'{p}pt']))
    nodes.append(helper.make_node('Transpose', [f'{p}pt'], [f'{p}p'], perm=[0, 1, 3, 2]))
    inits.append(_init(f'{p}axr', [2]))
    row_terms = []
    for dest in range(h):
        rank = dest + 1 if direction == 'up' else h - dest
        _greater_zero(nodes, inits, f'{p}p', f'{p}g{dest}', rank - 0.5)
        _less_than(nodes, inits, f'{p}p', f'{p}l{dest}', rank + 0.5)
        nodes.append(helper.make_node('Mul', [f'{p}g{dest}', f'{p}l{dest}'], [f'{p}e{dest}']))
        nodes.append(helper.make_node('Mul', [f'{p}e{dest}', f'{p}a'], [f'{p}ma{dest}']))
        nodes.append(helper.make_node('Mul', [f'{p}x', f'{p}ma{dest}'], [f'{p}m{dest}']))
        nodes.append(helper.make_node('ReduceSum', [f'{p}m{dest}', f'{p}axr'], [f'{p}r{dest}'], keepdims=1))
        pads = [0, 0, dest, 0, 0, 0, 30 - dest - 1, 30 - w]
        inits.append(_init(f'{p}pad{dest}', pads))
        inits.append(numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name=f'{p}pv{dest}'))
        nodes.append(helper.make_node('Pad', [f'{p}r{dest}', f'{p}pad{dest}', f'{p}pv{dest}'], [f'{p}row{dest}'], mode='constant'))
        row_terms.append(f'{p}row{dest}')
    _sum_nodes(nodes, row_terms, f'{p}y')
    inits.append(_init(f'{p}axc2', [1]))
    nodes.append(helper.make_node('ReduceSum', [f'{p}y', f'{p}axc2'], [f'{p}occraw'], keepdims=1))
    _greater_zero(nodes, inits, f'{p}occraw', f'{p}occ', 0.0)
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=f'{p}one'))
    nodes.append(helper.make_node('Sub', [f'{p}one', f'{p}occ'], [f'{p}zero']))
    zvec = np.zeros((1, 10, 1, 1), dtype=np.float32)
    zvec[0, 0, 0, 0] = 1.0
    inits.append(numpy_helper.from_array(zvec, name=f'{p}zvec'))
    nodes.append(helper.make_node('Mul', [f'{p}zero', f'{p}zvec'], [f'{p}zadd']))
    nodes.append(helper.make_node('Add', [f'{p}y', f'{p}zadd'], [f'{p}out']))
    return f'{p}out'


def _gravity_compact_subgraph(nodes: list[Any], inits: list[Any], h: int, w: int, direction: str, color: int | None = None) -> str:
    n, i = _slice_node('input', 'gx', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    if color is None:
        # All nonzero channels contribute to gravity movement
        n, i = _slice_node('gx', 'gnzch', [0, 1, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        inits.append(_init('gaxc', [1]))
        nodes.append(helper.make_node('ReduceSum', ['gnzch', 'gaxc'], ['gas'], keepdims=1))
        _greater_zero(nodes, inits, 'gas', 'ga', 0.0)
    else:
        # Only specific color channel moves
        _slice_channel(nodes, inits, color, 'gac_raw')
        _greater_zero(nodes, inits, 'gac_raw', 'ga', 0.0)
    nodes.append(helper.make_node('Transpose', ['ga'], ['gatr'], perm=[0, 1, 3, 2]))
    mat = np.triu(np.ones((h, h), dtype=np.float32)) if direction == 'up' else np.tril(np.ones((h, h), dtype=np.float32))
    inits.append(numpy_helper.from_array(mat, name='gmat'))
    nodes.append(helper.make_node('MatMul', ['gatr', 'gmat'], ['gpt']))
    nodes.append(helper.make_node('Transpose', ['gpt'], ['gp'], perm=[0, 1, 3, 2]))
    inits.append(_init('gaxr', [2]))
    row_terms = []
    for dest in range(h):
        rank = dest + 1 if direction == 'up' else h - dest
        _greater_zero(nodes, inits, 'gp', f'gg{dest}', rank - 0.5)
        _less_than(nodes, inits, 'gp', f'gl{dest}', rank + 0.5)
        nodes.append(helper.make_node('Mul', [f'gg{dest}', f'gl{dest}'], [f'ge{dest}']))
        nodes.append(helper.make_node('Mul', [f'ge{dest}', 'ga'], [f'gma{dest}']))
        nodes.append(helper.make_node('Mul', ['gx', f'gma{dest}'], [f'gm{dest}']))
        nodes.append(helper.make_node('ReduceSum', [f'gm{dest}', 'gaxr'], [f'gr{dest}'], keepdims=1))
        pads = [0, 0, dest, 0, 0, 0, h - dest - 1, 0]
        inits.append(_init(f'gpad{dest}', pads))
        inits.append(numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name=f'gpv{dest}'))
        nodes.append(helper.make_node('Pad', [f'gr{dest}', f'gpad{dest}', f'gpv{dest}'], [f'grow{dest}'], mode='constant'))
        row_terms.append(f'grow{dest}')
    _sum_nodes(nodes, row_terms, 'gy')
    nodes.append(helper.make_node('ReduceSum', ['gy', 'gaxc'], ['goccraw'], keepdims=1))
    _greater_zero(nodes, inits, 'goccraw', 'gocc', 0.0)
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name='gone'))
    nodes.append(helper.make_node('Sub', ['gone', 'gocc'], ['gzero']))
    zvec = np.zeros((1, 10, 1, 1), dtype=np.float32)
    zvec[0, 0, 0, 0] = 1.0
    inits.append(numpy_helper.from_array(zvec, name='gzvec'))
    nodes.append(helper.make_node('Mul', ['gzero', 'gzvec'], ['gzadd']))
    nodes.append(helper.make_node('Add', ['gy', 'gzadd'], ['gyhot']))
    return 'gyhot'


def _slice_channel(nodes: list[Any], inits: list[Any], color: int, dst: str) -> None:
    n, i = _slice_node('input', dst, [0, color, 0, 0], [1, color + 1, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)


def _greater_zero(nodes: list[Any], inits: list[Any], src: str, dst: str, threshold: float = 0.0) -> None:
    inits.append(numpy_helper.from_array(np.asarray(threshold, dtype=np.float32), name=f'{dst}t'))
    nodes.append(helper.make_node('Greater', [src, f'{dst}t'], [f'{dst}b']))
    nodes.append(helper.make_node('Cast', [f'{dst}b'], [dst], to=TensorProto.FLOAT))


def _same_size_conv_mask(nodes: list[Any], inits: list[Any], color: int, kernel: np.ndarray, dst: str, threshold: float) -> None:
    _slice_channel(nodes, inits, color, f'{dst}c')
    inits.append(numpy_helper.from_array(kernel.reshape(1, 1, 3, 3).astype(np.float32), name=f'{dst}w'))
    nodes.append(helper.make_node('Conv', [f'{dst}c', f'{dst}w'], [f'{dst}s'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
    _greater_zero(nodes, inits, f'{dst}s', dst, threshold)


def _cell_active(nodes: list[Any], inits: list[Any], r: int, c: int, dst: str) -> None:
    n, i = _slice_node('input', f'{dst}cell', [0, 0, r, c], [1, 10, r + 1, c + 1], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    inits.append(_init(f'{dst}axes', [1]))
    nodes.append(helper.make_node('ReduceSum', [f'{dst}cell', f'{dst}axes'], [dst], keepdims=1))


def _active_square_indicator(nodes: list[Any], inits: list[Any], n: int, dst: str) -> None:
    _cell_active(nodes, inits, n - 1, n - 1, f'{dst}br')
    if n < 30:
        _cell_active(nodes, inits, n, n, f'{dst}nx')
        inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=f'{dst}one'))
        nodes.append(helper.make_node('Sub', [f'{dst}one', f'{dst}nx'], [f'{dst}notnx']))
        nodes.append(helper.make_node('Mul', [f'{dst}br', f'{dst}notnx'], [dst]))
    else:
        nodes.append(helper.make_node('Identity', [f'{dst}br'], [dst]))


def _symmetry_copy_subgraph(nodes: list[Any], inits: list[Any], src: str, h: int, w: int, axis: str, bg: int, mode: str, prefix: str) -> str:
    if axis == 'horizontal':
        n, i = _gather_node(src, f'{prefix}r', 2, np.arange(h - 1, -1, -1, dtype=np.int64))
    elif axis == 'vertical':
        n, i = _gather_node(src, f'{prefix}r', 3, np.arange(w - 1, -1, -1, dtype=np.int64))
    elif axis == 'main_diag':
        nodes.append(helper.make_node('Transpose', [src], [f'{prefix}r'], perm=[0, 1, 3, 2]))
        n = i = None
    else:
        raise ValueError(f'Unsupported symmetry axis: {axis}')
    if axis != 'main_diag':
        nodes.append(n); inits.append(i)
    pads = [0, 0, 0, 0, 0, 0, 30 - h, 30 - w]
    nodes.append(helper.make_node('Pad', [f'{prefix}r', f'{prefix}p', f'{prefix}v'], [f'{prefix}ref30'], mode='constant'))
    inits.extend([_init(f'{prefix}p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name=f'{prefix}v')])
    n, i = _slice_node('input', f'{prefix}ibg', [0, bg, 0, 0], [1, bg + 1, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    n, i = _slice_node(f'{prefix}ref30', f'{prefix}rbg', [0, bg, 0, 0], [1, bg + 1, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=f'{prefix}one'))
    nodes.append(helper.make_node('Sub', [f'{prefix}one', f'{prefix}rbg'], [f'{prefix}rn']))
    if mode == 'fill_background':
        nodes.append(helper.make_node('Mul', [f'{prefix}ibg', f'{prefix}rn'], [f'{prefix}m']))
    elif mode == 'overwrite':
        nodes.append(helper.make_node('Identity', [f'{prefix}rn'], [f'{prefix}m']))
    else:
        raise ValueError(f'Unsupported symmetry mode: {mode}')
    nodes.append(helper.make_node('Mul', [f'{prefix}ref30', f'{prefix}m'], [f'{prefix}add']))
    inits.append(numpy_helper.from_array(np.ones((1, 10, 1, 1), dtype=np.float32), name=f'{prefix}allc'))
    nodes.append(helper.make_node('Mul', [f'{prefix}m', f'{prefix}allc'], [f'{prefix}mall']))
    nodes.append(helper.make_node('Sub', [f'{prefix}one', f'{prefix}mall'], [f'{prefix}keep']))
    nodes.append(helper.make_node('Mul', ['input', f'{prefix}keep'], [f'{prefix}base']))
    nodes.append(helper.make_node('Add', [f'{prefix}base', f'{prefix}add'], [f'{prefix}out']))
    return f'{prefix}out'


def _symmetry_copy_canvas_subgraph(nodes: list[Any], inits: list[Any], src: str, h: int, w: int, axis: str, bg: int, mode: str, prefix: str) -> str:
    """Mirror-copy within the top-left h x w window of a 30x30 canvas."""
    n, i = _slice_node(src, f'{prefix}win', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    if axis == 'horizontal':
        n, i = _gather_node(f'{prefix}win', f'{prefix}r', 2, np.arange(h - 1, -1, -1, dtype=np.int64))
        nodes.append(n); inits.append(i)
    elif axis == 'vertical':
        n, i = _gather_node(f'{prefix}win', f'{prefix}r', 3, np.arange(w - 1, -1, -1, dtype=np.int64))
        nodes.append(n); inits.append(i)
    else:
        raise ValueError(f'Unsupported canvas symmetry axis: {axis}')
    pads = [0, 0, 0, 0, 0, 0, 30 - h, 30 - w]
    nodes.append(helper.make_node('Pad', [f'{prefix}r', f'{prefix}p', f'{prefix}v'], [f'{prefix}ref30'], mode='constant'))
    inits.extend([_init(f'{prefix}p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name=f'{prefix}v')])
    n, i = _slice_node(src, f'{prefix}ibg', [0, bg, 0, 0], [1, bg + 1, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    n, i = _slice_node(f'{prefix}ref30', f'{prefix}rbg', [0, bg, 0, 0], [1, bg + 1, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=f'{prefix}one'))
    nodes.append(helper.make_node('Sub', [f'{prefix}one', f'{prefix}rbg'], [f'{prefix}rn']))
    if mode == 'fill_background':
        nodes.append(helper.make_node('Mul', [f'{prefix}ibg', f'{prefix}rn'], [f'{prefix}m']))
    elif mode == 'overwrite':
        nodes.append(helper.make_node('Identity', [f'{prefix}rn'], [f'{prefix}m']))
    else:
        raise ValueError(f'Unsupported symmetry mode: {mode}')
    nodes.append(helper.make_node('Mul', [f'{prefix}ref30', f'{prefix}m'], [f'{prefix}add']))
    inits.append(numpy_helper.from_array(np.ones((1, 10, 1, 1), dtype=np.float32), name=f'{prefix}allc'))
    nodes.append(helper.make_node('Mul', [f'{prefix}m', f'{prefix}allc'], [f'{prefix}mall']))
    nodes.append(helper.make_node('Sub', [f'{prefix}one', f'{prefix}mall'], [f'{prefix}keep']))
    nodes.append(helper.make_node('Mul', [src, f'{prefix}keep'], [f'{prefix}base']))
    nodes.append(helper.make_node('Add', [f'{prefix}base', f'{prefix}add'], [f'{prefix}out']))
    return f'{prefix}out'


def _nonzero_bbox_vectors(nodes: list[Any], inits: list[Any], prefix: str) -> tuple[str, str]:
    n, i = _slice_node('input', f'{prefix}nzch', [0, 1, 0, 0], [1, 10, 30, 30], [0, 1, 2, 3])
    nodes.append(n); inits.extend(i)
    inits.append(_init(f'{prefix}axc', [1]))
    nodes.append(helper.make_node('ReduceSum', [f'{prefix}nzch', f'{prefix}axc'], [f'{prefix}sum'], keepdims=0))
    _greater_zero(nodes, inits, f'{prefix}sum', f'{prefix}nz', 0.0)
    inits.append(_init(f'{prefix}axcols', [2]))
    nodes.append(helper.make_node('ReduceSum', [f'{prefix}nz', f'{prefix}axcols'], [f'{prefix}rowsum'], keepdims=0))
    inits.append(_init(f'{prefix}axrows', [1]))
    nodes.append(helper.make_node('ReduceSum', [f'{prefix}nz', f'{prefix}axrows'], [f'{prefix}colsum'], keepdims=0))
    _greater_zero(nodes, inits, f'{prefix}rowsum', f'{prefix}rowany', 0.0)
    _greater_zero(nodes, inits, f'{prefix}colsum', f'{prefix}colany', 0.0)
    lower = np.tril(np.ones((30, 30), dtype=np.float32))
    upper = np.triu(np.ones((30, 30), dtype=np.float32))
    inits.append(numpy_helper.from_array(lower, name=f'{prefix}low'))
    inits.append(numpy_helper.from_array(upper, name=f'{prefix}up'))
    nodes.append(helper.make_node('MatMul', [f'{prefix}rowany', f'{prefix}low'], [f'{prefix}rpre']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}rowany', f'{prefix}up'], [f'{prefix}rsuf']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}colany', f'{prefix}low'], [f'{prefix}cpre']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}colany', f'{prefix}up'], [f'{prefix}csuf']))
    nodes.append(helper.make_node('Mul', [f'{prefix}rpre', f'{prefix}rsuf'], [f'{prefix}rboth']))
    nodes.append(helper.make_node('Mul', [f'{prefix}cpre', f'{prefix}csuf'], [f'{prefix}cboth']))
    _greater_zero(nodes, inits, f'{prefix}rboth', f'{prefix}rowinside', 0.0)
    _greater_zero(nodes, inits, f'{prefix}cboth', f'{prefix}colinside', 0.0)
    return f'{prefix}rowinside', f'{prefix}colinside'


def _bbox_vectors_from_mask(nodes: list[Any], inits: list[Any], mask: str, prefix: str) -> tuple[str, str]:
    inits.append(_init(f'{prefix}axcols', [3]))
    nodes.append(helper.make_node('ReduceSum', [mask, f'{prefix}axcols'], [f'{prefix}rowsum4'], keepdims=0))
    inits.append(_init(f'{prefix}axrows', [2]))
    nodes.append(helper.make_node('ReduceSum', [mask, f'{prefix}axrows'], [f'{prefix}colsum4'], keepdims=0))
    inits.append(_init(f'{prefix}squeeze', [1]))
    nodes.append(helper.make_node('ReduceSum', [f'{prefix}rowsum4', f'{prefix}squeeze'], [f'{prefix}rowsum'], keepdims=0))
    nodes.append(helper.make_node('ReduceSum', [f'{prefix}colsum4', f'{prefix}squeeze'], [f'{prefix}colsum'], keepdims=0))
    _greater_zero(nodes, inits, f'{prefix}rowsum', f'{prefix}rowany', 0.0)
    _greater_zero(nodes, inits, f'{prefix}colsum', f'{prefix}colany', 0.0)
    lower = np.tril(np.ones((30, 30), dtype=np.float32))
    upper = np.triu(np.ones((30, 30), dtype=np.float32))
    inits.append(numpy_helper.from_array(lower, name=f'{prefix}low'))
    inits.append(numpy_helper.from_array(upper, name=f'{prefix}up'))
    nodes.append(helper.make_node('MatMul', [f'{prefix}rowany', f'{prefix}low'], [f'{prefix}rpre']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}rowany', f'{prefix}up'], [f'{prefix}rsuf']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}colany', f'{prefix}low'], [f'{prefix}cpre']))
    nodes.append(helper.make_node('MatMul', [f'{prefix}colany', f'{prefix}up'], [f'{prefix}csuf']))
    nodes.append(helper.make_node('Mul', [f'{prefix}rpre', f'{prefix}rsuf'], [f'{prefix}rboth']))
    nodes.append(helper.make_node('Mul', [f'{prefix}cpre', f'{prefix}csuf'], [f'{prefix}cboth']))
    _greater_zero(nodes, inits, f'{prefix}rboth', f'{prefix}rowinside', 0.0)
    _greater_zero(nodes, inits, f'{prefix}cboth', f'{prefix}colinside', 0.0)
    return f'{prefix}rowinside', f'{prefix}colinside'


def _largest_color_source(nodes: list[Any], inits: list[Any], prefix: str) -> str:
    terms = []
    masks = []
    for color in range(1, 10):
        n, i = _slice_node('input', f'{prefix}c{color}', [0, color, 0, 0], [1, color + 1, 30, 30], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        inits.append(_init(f'{prefix}ax{color}', [2, 3]))
        nodes.append(helper.make_node('ReduceSum', [f'{prefix}c{color}', f'{prefix}ax{color}'], [f'{prefix}cnt{color}'], keepdims=1))
    for color in range(1, 10):
        comps = []
        for other in range(1, 10):
            nodes.append(helper.make_node('GreaterOrEqual', [f'{prefix}cnt{color}', f'{prefix}cnt{other}'], [f'{prefix}ge{color}_{other}b']))
            nodes.append(helper.make_node('Cast', [f'{prefix}ge{color}_{other}b'], [f'{prefix}ge{color}_{other}'], to=TensorProto.FLOAT))
            comps.append(f'{prefix}ge{color}_{other}')
        cur = comps[0]
        for idx, comp in enumerate(comps[1:], 1):
            nodes.append(helper.make_node('Mul', [cur, comp], [f'{prefix}sel{color}_{idx}']))
            cur = f'{prefix}sel{color}_{idx}'
        nodes.append(helper.make_node('Mul', [f'{prefix}c{color}', cur], [f'{prefix}m{color}']))
        masks.append(f'{prefix}m{color}')
        vec = np.zeros((1, 10, 1, 1), dtype=np.float32)
        vec[0, color, 0, 0] = 1.0
        inits.append(numpy_helper.from_array(vec, name=f'{prefix}v{color}'))
        nodes.append(helper.make_node('Mul', [f'{prefix}m{color}', f'{prefix}v{color}'], [f'{prefix}t{color}']))
        terms.append(f'{prefix}t{color}')
    _sum_nodes(nodes, masks, f'{prefix}mask')
    inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=f'{prefix}one'))
    nodes.append(helper.make_node('Sub', [f'{prefix}one', f'{prefix}mask'], [f'{prefix}notmask']))
    zvec = np.zeros((1, 10, 1, 1), dtype=np.float32)
    zvec[0, 0, 0, 0] = 1.0
    inits.append(numpy_helper.from_array(zvec, name=f'{prefix}zv'))
    nodes.append(helper.make_node('Mul', [f'{prefix}notmask', f'{prefix}zv'], [f'{prefix}zero']))
    terms.append(f'{prefix}zero')
    _sum_nodes(nodes, terms, f'{prefix}src')
    return f'{prefix}src'


def _rank_compact_axis(nodes: list[Any], inits: list[Any], src: str, inside: str, axis: str, prefix: str, reverse: bool = False) -> str:
    upper = np.triu(np.ones((30, 30), dtype=np.float32))
    inits.append(numpy_helper.from_array(upper, name=f'{prefix}rankm'))
    nodes.append(helper.make_node('MatMul', [inside, f'{prefix}rankm'], [f'{prefix}rank']))
    if reverse:
        inits.append(_init(f'{prefix}tax', [1]))
        nodes.append(helper.make_node('ReduceSum', [inside, f'{prefix}tax'], [f'{prefix}total'], keepdims=1))
    terms = []
    for dest in range(30):
        if reverse:
            inits.append(numpy_helper.from_array(np.asarray(dest + 0.5, dtype=np.float32), name=f'{prefix}lo{dest}'))
            inits.append(numpy_helper.from_array(np.asarray(dest - 0.5, dtype=np.float32), name=f'{prefix}hi{dest}'))
            nodes.append(helper.make_node('Sub', [f'{prefix}total', f'{prefix}lo{dest}'], [f'{prefix}lot{dest}']))
            nodes.append(helper.make_node('Sub', [f'{prefix}total', f'{prefix}hi{dest}'], [f'{prefix}hit{dest}']))
            nodes.append(helper.make_node('Greater', [f'{prefix}rank', f'{prefix}lot{dest}'], [f'{prefix}gb{dest}']))
            nodes.append(helper.make_node('Cast', [f'{prefix}gb{dest}'], [f'{prefix}g{dest}'], to=TensorProto.FLOAT))
            nodes.append(helper.make_node('Less', [f'{prefix}rank', f'{prefix}hit{dest}'], [f'{prefix}lb{dest}']))
            nodes.append(helper.make_node('Cast', [f'{prefix}lb{dest}'], [f'{prefix}l{dest}'], to=TensorProto.FLOAT))
        else:
            _greater_zero(nodes, inits, f'{prefix}rank', f'{prefix}g{dest}', dest + 0.5)
            _less_than(nodes, inits, f'{prefix}rank', f'{prefix}l{dest}', dest + 1.5)
        nodes.append(helper.make_node('Mul', [f'{prefix}g{dest}', f'{prefix}l{dest}'], [f'{prefix}eq{dest}']))
        nodes.append(helper.make_node('Mul', [f'{prefix}eq{dest}', inside], [f'{prefix}sel{dest}']))
        if axis == 'row':
            inits.append(_init(f'{prefix}s{dest}shape', [1, 1, 1, 30]))
            nodes.append(helper.make_node('Reshape', [f'{prefix}sel{dest}', f'{prefix}s{dest}shape'], [f'{prefix}s{dest}4']))
            nodes.append(helper.make_node('Transpose', [src], [f'{prefix}t{dest}'], perm=[0, 1, 3, 2]))
            nodes.append(helper.make_node('Mul', [f'{prefix}t{dest}', f'{prefix}s{dest}4'], [f'{prefix}m{dest}']))
            inits.append(_init(f'{prefix}ax{dest}', [3]))
            nodes.append(helper.make_node('ReduceSum', [f'{prefix}m{dest}', f'{prefix}ax{dest}'], [f'{prefix}red{dest}'], keepdims=1))
            nodes.append(helper.make_node('Transpose', [f'{prefix}red{dest}'], [f'{prefix}line{dest}'], perm=[0, 1, 3, 2]))
            pads = [0, 0, dest, 0, 0, 0, 30 - dest - 1, 0]
        elif axis == 'col':
            inits.append(_init(f'{prefix}s{dest}shape', [1, 1, 1, 30]))
            nodes.append(helper.make_node('Reshape', [f'{prefix}sel{dest}', f'{prefix}s{dest}shape'], [f'{prefix}s{dest}4']))
            nodes.append(helper.make_node('Mul', [src, f'{prefix}s{dest}4'], [f'{prefix}m{dest}']))
            inits.append(_init(f'{prefix}ax{dest}', [3]))
            nodes.append(helper.make_node('ReduceSum', [f'{prefix}m{dest}', f'{prefix}ax{dest}'], [f'{prefix}line{dest}'], keepdims=1))
            pads = [0, 0, 0, dest, 0, 0, 0, 30 - dest - 1]
        else:
            raise ValueError(f'Unsupported compact axis: {axis}')
        inits.append(_init(f'{prefix}pad{dest}', pads))
        inits.append(numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name=f'{prefix}pv{dest}'))
        nodes.append(helper.make_node('Pad', [f'{prefix}line{dest}', f'{prefix}pad{dest}', f'{prefix}pv{dest}'], [f'{prefix}term{dest}'], mode='constant'))
        terms.append(f'{prefix}term{dest}')
    _sum_nodes(nodes, terms, f'{prefix}out')
    return f'{prefix}out'


def _marker_pattern_constants(pattern: Dict[str, int], marker: int) -> tuple[list[Any], list[Any]]:
    nodes = []
    inits = []
    _slice_channel(nodes, inits, marker, 'm')
    masks = []
    for idx, (key, color) in enumerate(pattern.items()):
        dr, dc = [int(v) for v in key.split(',')]
        kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
        kernel[0, 0, 1 - dr, 1 - dc] = 1.0
        name = f'p{idx}'
        inits.append(numpy_helper.from_array(kernel, name=f'{name}w'))
        nodes.append(helper.make_node('Conv', ['m', f'{name}w'], [f'{name}s'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        _greater_zero(nodes, inits, f'{name}s', f'{name}m', 0.0)
        masks.append((f'{name}m', int(color)))
    return nodes, inits, masks


def _pattern_match(nodes: list[Any], inits: list[Any], pattern: list[int], dst: str) -> None:
    terms = []
    for idx, color in enumerate(pattern):
        if int(color) < 0:
            continue
        dr, dc = divmod(idx, 3)
        dr -= 1
        dc -= 1
        _slice_channel(nodes, inits, int(color), f'{dst}c{idx}')
        kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
        kernel[0, 0, 1 - dr, 1 - dc] = 1.0
        inits.append(numpy_helper.from_array(kernel, name=f'{dst}w{idx}'))
        nodes.append(helper.make_node('Conv', [f'{dst}c{idx}', f'{dst}w{idx}'], [f'{dst}s{idx}'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        terms.append(f'{dst}s{idx}')
    if not terms:
        inits.append(numpy_helper.from_array(np.ones((1, 1, 30, 30), dtype=np.float32), name=f'{dst}one'))
        nodes.append(helper.make_node('Identity', [f'{dst}one'], [dst]))
        return
    cur = terms[0]
    for idx, term in enumerate(terms[1:], 1):
        nodes.append(helper.make_node('Add', [cur, term], [f'{dst}sum{idx}']))
        cur = f'{dst}sum{idx}'
    _greater_zero(nodes, inits, cur, dst, len(terms) - 0.5)


def _rectangle_fill_constants(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tl = []
    tr = []
    bl = []
    br = []
    interiors = []
    for r1 in range(h):
        for r2 in range(r1 + 2, h):
            for c1 in range(w):
                for c2 in range(c1 + 2, w):
                    tl.append(r1 * w + c1)
                    tr.append(r1 * w + c2)
                    bl.append(r2 * w + c1)
                    br.append(r2 * w + c2)
                    row = np.zeros((h * w,), dtype=np.float32)
                    for rr in range(r1 + 1, r2):
                        for cc in range(c1 + 1, c2):
                            row[rr * w + cc] = 1.0
                    interiors.append(row)
    return (
        np.asarray(tl, dtype=np.int64),
        np.asarray(tr, dtype=np.int64),
        np.asarray(bl, dtype=np.int64),
        np.asarray(br, dtype=np.int64),
        np.asarray(interiors, dtype=np.float32),
    )


def export_spatial_transform(params: Dict[str, Any], out_path: str | Path) -> None:
    """Export statique pour les transformations spatiales sur la zone utile.

    Params attendus:
    - kind: flip_vertical, flip_horizontal, rot90, rot180, rot270, shift, crop, pad, object_translate, overlay, tile
    - h, w: taille utile d'entrée dans le canevas 30x30
    - shift: dy, dx
    - crop: r0, c0, oh, ow
    - pad: r0, c0, oh, ow, bg
    """
    out_path = Path(out_path)
    kind = str(params['kind'])
    h, w = int(params['h']), int(params['w'])
    nodes = []
    inits = []

    input_info = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
    output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])

    if kind == 'shift':
        dy, dx = int(params['dy']), int(params['dx'])
        sr0, sr1 = max(0, -dy), min(h, h - dy)
        sc0, sc1 = max(0, -dx), min(w, w - dx)
        dr0, dc0 = max(0, dy), max(0, dx)
        n, i = _slice_node('input', 'x', [0, 0, sr0, sc0], [1, 10, sr1, sc1], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        moved_h, moved_w = max(0, sr1 - sr0), max(0, sc1 - sc0)
        pads = [0, 0, dr0, dc0, 0, 0, 30 - dr0 - moved_h, 30 - dc0 - moved_w]
        nodes.append(helper.make_node('Pad', ['x', 'p', 'v'], ['y'], mode='constant'))
        inits.extend([_init('p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='v')])
        nodes.append(helper.make_node('Add', ['y', 'm'], ['output']))
        inits.append(numpy_helper.from_array(_shift_fill_mask(h, w, dy, dx, moved_h, moved_w), name='m'))
    elif kind == 'crop':
        r0, c0 = int(params['r0']), int(params['c0'])
        oh, ow = int(params['oh']), int(params['ow'])
        n, i = _slice_node('input', 'x', [0, 0, r0, c0], [1, 10, r0 + oh, c0 + ow], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        n, i = _pad_to_30('x', oh, ow)
        nodes.append(n); inits.extend(i)
    elif kind == 'pad':
        r0, c0 = int(params['r0']), int(params['c0'])
        oh, ow = int(params['oh']), int(params['ow'])
        bg = int(params['bg'])
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        pads = [0, 0, r0, c0, 0, 0, 30 - r0 - h, 30 - c0 - w]
        nodes.append(helper.make_node('Pad', ['x', 'p', 'v'], ['y'], mode='constant'))
        inits.extend([_init('p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='v')])
        nodes.append(helper.make_node('Add', ['y', 'm'], ['output']))
        inits.append(numpy_helper.from_array(_pad_fill_mask(h, w, oh, ow, r0, c0, bg), name='m'))
    elif kind == 'pad_symmetry_pipeline':
        r0, c0 = int(params['r0']), int(params['c0'])
        oh, ow = int(params['oh']), int(params['ow'])
        bg = int(params.get('bg', 0))
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        pads = [0, 0, r0, c0, 0, 0, 30 - r0 - h, 30 - c0 - w]
        nodes.append(helper.make_node('Pad', ['x', 'p', 'v'], ['padded0'], mode='constant'))
        inits.extend([_init('p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='v')])
        inits.append(numpy_helper.from_array(_pad_fill_mask(h, w, oh, ow, r0, c0, bg), name='pm'))
        nodes.append(helper.make_node('Add', ['padded0', 'pm'], ['padded']))
        cur = 'padded'
        for idx, op in enumerate(params['ops']):
            cur = _symmetry_copy_canvas_subgraph(
                nodes,
                inits,
                cur,
                oh,
                ow,
                str(op['axis']),
                int(op.get('bg', bg)),
                str(op.get('mode', 'fill_background')),
                f'ps{idx}',
            )
        nodes.append(helper.make_node('Identity', [cur], ['output']))
    elif kind == 'panel_compare':
        orientation = str(params['orientation'])
        ph, pw = int(params['ph']), int(params['pw'])
        predicate = str(params['predicate'])
        active, bg = int(params['active']), int(params['bg'])

        if orientation == 'vertical':
            n, i = _slice_node('input', 'pa', [0, 0, 0, 0], [1, 10, ph, pw], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)
            n, i = _slice_node('input', 'pb', [0, 0, 0, pw + 1], [1, 10, ph, pw + 1 + pw], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)
        elif orientation == 'horizontal':
            n, i = _slice_node('input', 'pa', [0, 0, 0, 0], [1, 10, ph, pw], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)
            n, i = _slice_node('input', 'pb', [0, 0, ph + 1, 0], [1, 10, ph + 1 + ph, pw], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)
        else:
            raise ValueError(f'Unsupported panel orientation: {orientation}')

        def slice_panel_channel(src: str, color: int, dst: str) -> None:
            n, i = _slice_node(src, dst, [0, color, 0, 0], [1, color + 1, ph, pw], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)

        inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name='pcone'))
        if predicate in {'eq', 'neq'}:
            nodes.append(helper.make_node('Mul', ['pa', 'pb'], ['pcmatch10']))
            inits.append(_init('pcax', [1]))
            nodes.append(helper.make_node('ReduceSum', ['pcmatch10', 'pcax'], ['pcsame'], keepdims=1))
            if predicate == 'eq':
                mask = 'pcsame'
            else:
                nodes.append(helper.make_node('Sub', ['pcone', 'pcsame'], ['pcdiff']))
                mask = 'pcdiff'
        else:
            if predicate == 'colors':
                ca, cb = int(params['color_a']), int(params['color_b'])
                slice_panel_channel('pa', ca, 'pca')
                slice_panel_channel('pb', cb, 'pcb')
                nodes.append(helper.make_node('Mul', ['pca', 'pcb'], ['pcmask']))
                mask = 'pcmask'
            else:
                slice_panel_channel('pa', 0, 'pcaz')
                slice_panel_channel('pb', 0, 'pcbz')
                nodes.append(helper.make_node('Sub', ['pcone', 'pcaz'], ['pcanz']))
                nodes.append(helper.make_node('Sub', ['pcone', 'pcbz'], ['pcbnz']))
                if predicate == 'both_zero':
                    nodes.append(helper.make_node('Mul', ['pcaz', 'pcbz'], ['pcmask']))
                elif predicate == 'left_zero_right_nonzero':
                    nodes.append(helper.make_node('Mul', ['pcaz', 'pcbnz'], ['pcmask']))
                elif predicate == 'left_nonzero_right_zero':
                    nodes.append(helper.make_node('Mul', ['pcanz', 'pcbz'], ['pcmask']))
                elif predicate == 'both_nonzero':
                    nodes.append(helper.make_node('Mul', ['pcanz', 'pcbnz'], ['pcmask']))
                else:
                    raise ValueError(f'Unsupported panel predicate: {predicate}')
                mask = 'pcmask'

        avec = np.zeros((1, 10, 1, 1), dtype=np.float32)
        avec[0, active, 0, 0] = 1.0
        bvec = np.zeros((1, 10, 1, 1), dtype=np.float32)
        bvec[0, bg, 0, 0] = 1.0
        inits.append(numpy_helper.from_array(avec, name='pcav'))
        inits.append(numpy_helper.from_array(bvec, name='pcbv'))
        nodes.append(helper.make_node('Mul', [mask, 'pcav'], ['pcactive']))
        nodes.append(helper.make_node('Sub', ['pcone', mask], ['pcinactive']))
        nodes.append(helper.make_node('Mul', ['pcinactive', 'pcbv'], ['pcbg']))
        nodes.append(helper.make_node('Add', ['pcactive', 'pcbg'], ['pcy']))
        n, i = _pad_to_30('pcy', ph, pw)
        nodes.append(n); inits.extend(i)
    elif kind == 'object_translate':
        r0, c0 = int(params['r0']), int(params['c0'])
        oh, ow = int(params['oh']), int(params['ow'])
        dr0, dc0 = int(params['dst_r0']), int(params['dst_c0'])
        bg = int(params['bg'])
        n, i = _slice_node('input', 'x', [0, 0, r0, c0], [1, 10, r0 + oh, c0 + ow], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        pads = [0, 0, dr0, dc0, 0, 0, 30 - dr0 - oh, 30 - dc0 - ow]
        nodes.append(helper.make_node('Pad', ['x', 'p', 'v'], ['y'], mode='constant'))
        inits.extend([_init('p', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='v')])
        nodes.append(helper.make_node('Add', ['y', 'm'], ['output']))
        inits.append(numpy_helper.from_array(_bg_mask(h, w, dr0, dc0, oh, ow, bg), name='m'))
    elif kind == 'overlay':
        keep, add = _overlay_constants(h, w, params['set_grid'], params['set_mask'])
        nodes.append(helper.make_node('Mul', ['input', 'k'], ['x']))
        nodes.append(helper.make_node('Add', ['x', 'a'], ['output']))
        inits.extend([numpy_helper.from_array(keep, name='k'), numpy_helper.from_array(add, name='a')])
    elif kind == 'tile':
        oh, ow = int(params['oh']), int(params['ow'])
        row_reps, col_reps = int(params['row_reps']), int(params['col_reps'])
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        nodes.append(helper.make_node('Tile', ['x', 'r'], ['y']))
        inits.append(_init('r', [1, 1, row_reps, col_reps]))
        n, i = _slice_node('y', 'z', [0, 0, 0, 0], [1, 10, oh, ow], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        n, i = _pad_to_30('z', oh, ow)
        nodes.append(n); inits.extend(i)
    elif kind == 'scale_nn':
        k = int(params['k'])
        oh, ow = h * k, w * k
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        row_idx = np.repeat(np.arange(h, dtype=np.int64), k)
        col_idx = np.repeat(np.arange(w, dtype=np.int64), k)
        n, i = _gather_node('x', 'r', 2, row_idx)
        nodes.append(n); inits.append(i)
        n, i = _gather_node('r', 's', 3, col_idx)
        nodes.append(n); inits.append(i)
        n, i = _pad_to_30('s', oh, ow)
        nodes.append(n); inits.extend(i)
    elif kind == 'symmetry_full_canvas_direct':
        axis = str(params['axis'])
        if axis == 'horizontal':
            n, i = _gather_node('input', 'output', 2, np.arange(29, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i)
        elif axis == 'vertical':
            n, i = _gather_node('input', 'output', 3, np.arange(29, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i)
        elif axis == 'main_diag':
            nodes.append(helper.make_node('Transpose', ['input'], ['output'], perm=[0, 1, 3, 2]))
        elif axis == 'anti_diag':
            nodes.append(helper.make_node('Transpose', ['input'], ['sfd_t'], perm=[0, 1, 3, 2]))
            n, i = _gather_node('sfd_t', 'output', 2, np.arange(29, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i)
        else:
            raise ValueError(f'Unsupported direct symmetry axis: {axis}')
    elif kind in {'symmetry_completion', 'symmetry_copy'}:
        axis = str(params['axis'])
        bg = int(params.get('bg', 0))
        mode = str(params.get('mode', 'fill_background'))
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        out_name = _symmetry_copy_subgraph(nodes, inits, 'x', h, w, axis, bg, mode, 'sym')
        nodes.append(helper.make_node('Identity', [out_name], ['output']))
    elif kind == 'symmetry_copy_crop':
        axis = str(params['axis'])
        bg = int(params.get('bg', 0))
        mode = str(params.get('mode', 'fill_background'))
        r0, c0 = int(params['r0']), int(params['c0'])
        oh, ow = int(params['oh']), int(params['ow'])
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        out_name = _symmetry_copy_subgraph(nodes, inits, 'x', h, w, axis, bg, mode, 'sc')
        n, i = _slice_node(out_name, 'sccrop', [0, 0, r0, c0], [1, 10, r0 + oh, c0 + ow], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        n, i = _pad_to_30('sccrop', oh, ow)
        nodes.append(n); inits.extend(i)
    elif kind == 'bbox_fill_zero_nonzero':
        fill = int(params['fill'])
        _dynamic_nonzero_bbox_mask(nodes, inits, 'bbmask')
        _slice_channel(nodes, inits, 0, 'bbzero')
        nodes.append(helper.make_node('Mul', ['bbmask', 'bbzero'], ['bbm']))
        _compose_delta(nodes, inits, 'bbm', 0, fill)
    elif kind == 'component_crop_nonzero':
        rowinside, colinside = _nonzero_bbox_vectors(nodes, inits, 'cc')
        row_compacted = _rank_compact_axis(nodes, inits, 'input', rowinside, 'row', 'ccr')
        outn = _rank_compact_axis(nodes, inits, row_compacted, colinside, 'col', 'ccc')
        nodes.append(helper.make_node('Identity', [outn], ['output']))
    elif kind == 'component_crop_nonzero_symmetry':
        axis = str(params['axis'])
        rowinside, colinside = _nonzero_bbox_vectors(nodes, inits, 'cs')
        row_compacted = _rank_compact_axis(nodes, inits, 'input', rowinside, 'row', 'csr', reverse=(axis == 'horizontal'))
        outn = _rank_compact_axis(nodes, inits, row_compacted, colinside, 'col', 'csc', reverse=(axis == 'vertical'))
        nodes.append(helper.make_node('Identity', [outn], ['output']))
    elif kind == 'component_crop_largest_color':
        src = _largest_color_source(nodes, inits, 'lc')
        rowinside, colinside = _bbox_vectors_from_mask(nodes, inits, 'lcmask', 'lcb')
        row_compacted = _rank_compact_axis(nodes, inits, src, rowinside, 'row', 'lcr')
        outn = _rank_compact_axis(nodes, inits, row_compacted, colinside, 'col', 'lcc')
        nodes.append(helper.make_node('Identity', [outn], ['output']))
    elif kind == 'flood_fill_regions':
        fill = int(params['fill'])
        _flood_fill_mask(nodes, inits, 'ffholes')
        _compose_delta(nodes, inits, 'ffholes', 0, fill)
    elif kind == 'component_recolor_singletons':
        src, dst = int(params['src']), int(params['dst'])
        _slice_channel(nodes, inits, src, 'crs')
        kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
        kernel[0, 0, 1, 1] = 1.0
        kernel[0, 0, 0, 1] = 1.0
        kernel[0, 0, 2, 1] = 1.0
        kernel[0, 0, 1, 0] = 1.0
        kernel[0, 0, 1, 2] = 1.0
        inits.append(numpy_helper.from_array(kernel, name='crw'))
        nodes.append(helper.make_node('Conv', ['crs', 'crw'], ['crcnt'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        _greater_zero(nodes, inits, 'crcnt', 'crgt', 0.5)
        _less_than(nodes, inits, 'crcnt', 'crlt', 1.5)
        nodes.append(helper.make_node('Mul', ['crgt', 'crlt'], ['crone']))
        nodes.append(helper.make_node('Mul', ['crone', 'crs'], ['crm']))
        _compose_delta(nodes, inits, 'crm', src, dst)
    elif kind == 'gravity_compact':
        direction = str(params['direction'])
        color = params.get('color')
        if direction not in {'up', 'down'}:
            raise ValueError(f'Unsupported gravity direction: {direction}')
        outn = _gravity_compact_subgraph(nodes, inits, h, w, direction, color=color)
        n, i = _pad_to_30(outn, h, w)
        nodes.append(n); inits.extend(i)
    elif kind == 'gravity_compact_variable':
        direction = str(params['direction'])
        color = params.get('color')
        min_n = int(params.get('min_n', 1))
        max_n = int(params.get('max_n', 30))
        if direction not in {'up', 'down'}:
            raise ValueError(f'Unsupported gravity direction: {direction}')
        terms = []
        for nsize in range(min_n, max_n + 1):
            outn = _gravity_compact_subgraph_prefixed(nodes, inits, 'input', nsize, nsize, direction, f'gv{nsize}_', color=color)
            _active_square_indicator(nodes, inits, nsize, f'gvi{nsize}')
            nodes.append(helper.make_node('Mul', [outn, f'gvi{nsize}'], [f'gvt{nsize}']))
            terms.append(f'gvt{nsize}')
        cur = terms[0]
        for idx, term in enumerate(terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur, term], [f'gvsum{idx}']))
            cur = f'gvsum{idx}'
        nodes.append(helper.make_node('Identity', [cur], ['output']))
    elif kind == 'symmetry_square_variable':
        axis = str(params['axis'])
        bg = int(params.get('bg', 0))
        mode = str(params.get('mode', 'overwrite'))
        min_n = int(params.get('min_n', 1))
        max_n = int(params.get('max_n', 30))
        terms = []
        for nsize in range(min_n, max_n + 1):
            n, i = _slice_node('input', f'vx{nsize}', [0, 0, 0, 0], [1, 10, nsize, nsize], [0, 1, 2, 3])
            nodes.append(n); inits.extend(i)
            outn = _symmetry_copy_subgraph(nodes, inits, f'vx{nsize}', nsize, nsize, axis, bg, mode, f'v{nsize}')
            _active_square_indicator(nodes, inits, nsize, f'vi{nsize}')
            nodes.append(helper.make_node('Mul', [outn, f'vi{nsize}'], [f'vt{nsize}']))
            terms.append(f'vt{nsize}')
        cur = terms[0]
        for idx, term in enumerate(terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur, term], [f'vsum{idx}']))
            cur = f'vsum{idx}'
        nodes.append(helper.make_node('Identity', [cur], ['output']))
    elif kind == 'adjacent_recolor':
        src, dst, adj = int(params['src']), int(params['dst']), int(params['adj'])
        mode = str(params.get('mode', '8' if int(params.get('diagonal', 1)) else '4'))
        threshold = float(params.get('threshold', 1))
        kernel = np.ones((3, 3), dtype=np.float32)
        kernel[1, 1] = 0.0
        if mode in {'4', 'orthogonal'}:
            kernel[0, 0] = kernel[0, 2] = kernel[2, 0] = kernel[2, 2] = 0.0
        elif mode in {'diag', 'diagonal'}:
            kernel[0, 1] = kernel[1, 0] = kernel[1, 2] = kernel[2, 1] = 0.0
        _same_size_conv_mask(nodes, inits, adj, kernel, 'a', threshold - 0.5)
        _slice_channel(nodes, inits, src, 's')
        nodes.append(helper.make_node('Mul', ['a', 's'], ['m']))
        _compose_delta(nodes, inits, 'm', src, dst)
    elif kind == 'pattern_recolor':
        src, dst = int(params['src']), int(params['dst'])
        _pattern_match(nodes, inits, [int(v) for v in params['pattern']], 'pm')
        _slice_channel(nodes, inits, src, 'ps')
        nodes.append(helper.make_node('Mul', ['pm', 'ps'], ['m']))
        _compose_delta(nodes, inits, 'm', src, dst)
    elif kind == 'zero_marker_halo':
        marker, fill = int(params['marker']), int(params['fill'])
        diagonal = bool(int(params.get('diagonal', 1)))
        kernel = np.ones((3, 3), dtype=np.float32)
        kernel[1, 1] = 0.0
        if not diagonal:
            kernel[0, 0] = kernel[0, 2] = kernel[2, 0] = kernel[2, 2] = 0.0
        _same_size_conv_mask(nodes, inits, marker, kernel, 'a', 0.0)
        _slice_channel(nodes, inits, 0, 'zero')
        nodes.append(helper.make_node('Mul', ['a', 'zero'], ['m']))
        _compose_delta(nodes, inits, 'm', 0, fill)
    elif kind == 'blank_border_fill':
        fill = int(params['fill'])
        _slice_channel(nodes, inits, 0, 'zero')
        kernel = np.zeros((3, 3), dtype=np.float32)
        kernel[1, 1] = 1.0
        kernel[0, 1] = 1.0
        kernel[1, 0] = 1.0
        kernel[1, 2] = 1.0
        kernel[2, 1] = 1.0
        inits.append(numpy_helper.from_array(kernel.reshape(1, 1, 3, 3).astype(np.float32), name='bw'))
        nodes.append(helper.make_node('Conv', ['zero', 'bw'], ['bs'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        _greater_zero(nodes, inits, 'bs', 'nz', 0.5)
        inits.append(numpy_helper.from_array(np.asarray(4.5, dtype=np.float32), name='bt'))
        nodes.append(helper.make_node('Less', ['bs', 'bt'], ['bb']))
        nodes.append(helper.make_node('Cast', ['bb'], ['b'], to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Mul', ['zero', 'b'], ['m']))
        _compose_delta(nodes, inits, 'm', 0, fill)
    elif kind == 'cross_interior_recolor':
        src, dst = int(params['src']), int(params['dst'])
        kernel = np.zeros((3, 3), dtype=np.float32)
        kernel[1, 1] = 1.0
        kernel[0, 1] = 1.0
        kernel[1, 0] = 1.0
        kernel[1, 2] = 1.0
        kernel[2, 1] = 1.0
        _same_size_conv_mask(nodes, inits, src, kernel, 'm', 4.5)
        _compose_delta(nodes, inits, 'm', src, dst)
    elif kind == 'plus_component_recolor':
        src, dst = int(params['src']), int(params['dst'])
        kernel = np.zeros((3, 3), dtype=np.float32)
        kernel[1, 1] = 1.0
        kernel[0, 1] = 1.0
        kernel[1, 0] = 1.0
        kernel[1, 2] = 1.0
        kernel[2, 1] = 1.0
        _same_size_conv_mask(nodes, inits, src, kernel, 'c', 4.5)
        inits.append(numpy_helper.from_array(kernel.reshape(1, 1, 3, 3).astype(np.float32), name='kw'))
        nodes.append(helper.make_node('Conv', ['c', 'kw'], ['ds'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
        _greater_zero(nodes, inits, 'ds', 'dil', 0.0)
        _slice_channel(nodes, inits, src, 's')
        nodes.append(helper.make_node('Mul', ['dil', 's'], ['m']))
        _compose_delta(nodes, inits, 'm', src, dst)
    elif kind == 'marker_stencil':
        marker = int(params['marker'])
        pattern_nodes, pattern_inits, masks = _marker_pattern_constants(params['pattern'], marker)
        nodes.extend(pattern_nodes); inits.extend(pattern_inits)
        add_terms = []
        union_terms = []
        for idx, (mask_name, color) in enumerate(masks):
            vec = np.zeros((1, 10, 1, 1), dtype=np.float32)
            vec[0, color, 0, 0] = 1.0
            inits.append(numpy_helper.from_array(vec, name=f'v{idx}'))
            nodes.append(helper.make_node('Mul', [mask_name, f'v{idx}'], [f'a{idx}']))
            add_terms.append(f'a{idx}')
            union_terms.append(mask_name)
        cur_union = union_terms[0]
        for idx, term in enumerate(union_terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur_union, term], [f'u{idx}']))
            cur_union = f'u{idx}'
        _greater_zero(nodes, inits, cur_union, 'u', 0.0)
        inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name='one'))
        nodes.append(helper.make_node('Sub', ['one', 'u'], ['keep']))
        nodes.append(helper.make_node('Mul', ['input', 'keep'], ['base']))
        cur_add = add_terms[0]
        for idx, term in enumerate(add_terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur_add, term], [f'as{idx}']))
            cur_add = f'as{idx}'
        nodes.append(helper.make_node('Add', ['base', cur_add], ['output']))
    elif kind == 'hollow_square_to_plus':
        src, dst = int(params['src']), int(params['dst'])
        ring = np.ones((3, 3), dtype=np.float32)
        ring[1, 1] = 0.0
        _same_size_conv_mask(nodes, inits, src, ring, 'ring', 7.5)
        _slice_channel(nodes, inits, 0, 'zero')
        nodes.append(helper.make_node('Mul', ['ring', 'zero'], ['centers']))
        masks = []
        pattern = {
            (0, 0): dst, (-1, 0): dst, (1, 0): dst, (0, -1): dst, (0, 1): dst,
            (-1, -1): 0, (-1, 1): 0, (1, -1): 0, (1, 1): 0,
        }
        for idx, ((dr, dc), color) in enumerate(pattern.items()):
            kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
            kernel[0, 0, 1 - dr, 1 - dc] = 1.0
            inits.append(numpy_helper.from_array(kernel, name=f'h{idx}w'))
            nodes.append(helper.make_node('Conv', ['centers', f'h{idx}w'], [f'h{idx}s'], pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
            _greater_zero(nodes, inits, f'h{idx}s', f'h{idx}m', 0.0)
            masks.append((f'h{idx}m', color))
        add_terms = []
        union_terms = []
        for idx, (mask_name, color) in enumerate(masks):
            vec = np.zeros((1, 10, 1, 1), dtype=np.float32)
            vec[0, color, 0, 0] = 1.0
            inits.append(numpy_helper.from_array(vec, name=f'hv{idx}'))
            nodes.append(helper.make_node('Mul', [mask_name, f'hv{idx}'], [f'ha{idx}']))
            add_terms.append(f'ha{idx}')
            union_terms.append(mask_name)
        cur_union = union_terms[0]
        for idx, term in enumerate(union_terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur_union, term], [f'hu{idx}']))
            cur_union = f'hu{idx}'
        _greater_zero(nodes, inits, cur_union, 'hu', 0.0)
        inits.append(numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name='hone'))
        nodes.append(helper.make_node('Sub', ['hone', 'hu'], ['hkeep']))
        nodes.append(helper.make_node('Mul', ['input', 'hkeep'], ['hbase']))
        cur_add = add_terms[0]
        for idx, term in enumerate(add_terms[1:], 1):
            nodes.append(helper.make_node('Add', [cur_add, term], [f'has{idx}']))
            cur_add = f'has{idx}'
        nodes.append(helper.make_node('Add', ['hbase', cur_add], ['output']))
    elif kind == 'marker_rectangle_fill':
        marker, fill = int(params['marker']), int(params['fill'])
        tl, tr, bl, br, interiors = _rectangle_fill_constants(h, w)
        n, i = _slice_node('input', 'mc', [0, marker, 0, 0], [1, marker + 1, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        inits.append(_init('flatshape', [1, h * w]))
        nodes.append(helper.make_node('Reshape', ['mc', 'flatshape'], ['mf']))
        for name, idxs in (('tl', tl), ('tr', tr), ('bl', bl), ('br', br)):
            inits.append(_init(f'{name}i', idxs))
            nodes.append(helper.make_node('Gather', ['mf', f'{name}i'], [name], axis=1))
        nodes.append(helper.make_node('Mul', ['tl', 'tr'], ['top']))
        nodes.append(helper.make_node('Mul', ['bl', 'br'], ['bot']))
        nodes.append(helper.make_node('Mul', ['top', 'bot'], ['rects']))
        inits.append(numpy_helper.from_array(interiors, name='imat'))
        nodes.append(helper.make_node('MatMul', ['rects', 'imat'], ['fills_flat']))
        _greater_zero(nodes, inits, 'fills_flat', 'fills_bool', 0.0)
        inits.append(_init('mshape', [1, 1, h, w]))
        nodes.append(helper.make_node('Reshape', ['fills_bool', 'mshape'], ['fills']))
        pads = [0, 0, 0, 0, 0, 0, 30 - h, 30 - w]
        nodes.append(helper.make_node('Pad', ['fills', 'rp', 'rv'], ['fills30'], mode='constant'))
        inits.extend([_init('rp', pads), numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name='rv')])
        _slice_channel(nodes, inits, 0, 'zero')
        nodes.append(helper.make_node('Mul', ['fills30', 'zero'], ['m']))
        _compose_delta(nodes, inits, 'm', 0, fill)
    elif kind == 'row_col_intersections':
        marker, fill = int(params['marker']), int(params['fill'])
        row, col = int(params['row']), int(params['col'])
        n, i = _slice_node('input', 'r', [0, marker, 0, col], [1, marker + 1, 30, col + 1], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        n, i = _slice_node('input', 'c', [0, marker, row, 0], [1, marker + 1, row + 1, 30], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        _slice_channel(nodes, inits, 0, 'zero')
        nodes.append(helper.make_node('Mul', ['r', 'c'], ['rc']))
        nodes.append(helper.make_node('Mul', ['rc', 'zero'], ['m']))
        _compose_delta(nodes, inits, 'm', 0, fill)
    else:
        n, i = _slice_node('input', 'x', [0, 0, 0, 0], [1, 10, h, w], [0, 1, 2, 3])
        nodes.append(n); inits.extend(i)
        cur = 'x'
        out_h, out_w = h, w
        if kind == 'flip_vertical':
            n, i = _gather_node(cur, 'y', 2, np.arange(h - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i); cur = 'y'
        elif kind == 'flip_horizontal':
            n, i = _gather_node(cur, 'y', 3, np.arange(w - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i); cur = 'y'
        elif kind == 'rot180':
            n, i = _gather_node(cur, 'y', 2, np.arange(h - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i)
            n, i = _gather_node('y', 'z', 3, np.arange(w - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i); cur = 'z'
        elif kind == 'rot90':
            nodes.append(helper.make_node('Transpose', [cur], ['y'], perm=[0, 1, 3, 2]))
            n, i = _gather_node('y', 'z', 2, np.arange(w - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i); cur = 'z'; out_h, out_w = w, h
        elif kind == 'rot270':
            nodes.append(helper.make_node('Transpose', [cur], ['y'], perm=[0, 1, 3, 2]))
            n, i = _gather_node('y', 'z', 3, np.arange(h - 1, -1, -1, dtype=np.int64))
            nodes.append(n); inits.append(i); cur = 'z'; out_h, out_w = w, h
        else:
            raise ValueError(f'Unsupported spatial transform: {kind}')
        n, i = _pad_to_30(cur, out_h, out_w)
        nodes.append(n); inits.extend(i)

    graph = helper.make_graph(nodes, 'g', [input_info], [output_info], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=10)
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_path)
