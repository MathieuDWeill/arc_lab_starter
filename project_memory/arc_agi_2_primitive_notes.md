# ARC-AGI-2 Primitive Notes

Extracted corpus: `/Users/mathieu/Downloads/arc_agi_2_main/ARC-AGI-2-main`. Task counts: training `1000`, evaluation `120`, total `1120`.

This is a lightweight primitive miner over ARC-AGI-2 input/output pairs. It does not map ARC-AGI-2 IDs to NeuroGolf IDs and does not train or generate ONNX. Labels are heuristic high-level signals only.

## Counts

| primitive | ARC-AGI-2 count | representative IDs | risk | NeuroGolf family |
|---|---:|---|---|---|
| panel/separator logic | 1053 | training/007bbfb7 training/009d5c81 training/00d62c1b training/00dbd492 training/017c7c7b | low/medium | `panel_compare, separator_grid_compression` |
| component size/shape/color logic | 773 | training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/03560426 | high | `component_recolor, largest_component, component_filter` |
| object move/copy/translate | 675 | training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/045e512c | medium/high | `object_translate, object_copy_paste` |
| bbox / bounding box | 510 | training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/03560426 | medium | `bbox_inside_overlay, bbox_outside_overlay, draw_bbox_rectangle` |
| fill holes/enclosed regions | 476 | training/00d62c1b training/00dbd492 training/025d127b training/03560426 training/045e512c | high | `flood_fill_regions, fill_holes` |
| periodic/tile continuation | 435 | training/00576224 training/007bbfb7 training/00d62c1b training/017c7c7b training/0520fde7 | medium | `scale_repeat, simple_tiling, pattern_continuation` |
| row/column masks | 325 | training/00d62c1b training/00dbd492 training/08ed6ac7 training/0b17323b training/0d3d703e | medium | `row_col_mask_intersection, rectangle_border, outside_bbox_overlay` |
| crop/object extraction | 268 | training/0520fde7 training/0a1d4ef5 training/0b148d64 training/0bb8deee training/0c9aba6e | medium/high | `fixed_crop, object_bbox_crop, component_crop` |
| specific-color bbox mask recolor | 232 | training/00d62c1b training/00dbd492 training/0b17323b training/0e671a1a training/11852cab | medium | `bbox_specific_source_overlay` |
| stencil/marker stamping | 232 | training/00d62c1b training/00dbd492 training/0b17323b training/0e671a1a training/11852cab | medium/high | `pattern3x3, marker_halo, stencil_stamp` |
| line drawing / connect markers | 74 | training/00d62c1b training/0b17323b training/17b80ad2 training/18286ef8 training/22233c11 | medium/high | `line_draw_extend, marker_line_completion` |
| symmetry/mirror | 54 | training/0a938d79 training/137f0df0 training/14b8e18c training/17b866bd training/1bfc4729 | low but low upside | `symmetry_completion, symmetry_copy` |

## Notes by Primitive

### bbox / bounding box

- Count: `510` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/03560426 training/05269061 training/05a7bcf2 training/05f2a901`.
- Likely NeuroGolf ONNX template: `bbox_inside_overlay, bbox_outside_overlay, draw_bbox_rectangle`.
- Likely safe ops: `Slice, ReduceSum, Greater, fixed triangular MatMul, And/Or/Not, Concat`.
- Static ONNX risk: medium.
- Existing repo/probe relationship: partial/proven task-specific.
- NeuroGolf candidates from current reports: task070 positive; task251/task090 filled-bbox; task196/task279 rejected as simple bbox until proven.

### specific-color bbox mask recolor

- Count: `232` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00d62c1b training/00dbd492 training/0b17323b training/0e671a1a training/11852cab training/13f06aa5 training/14754a24 training/1478ab18`.
- Likely NeuroGolf ONNX template: `bbox_specific_source_overlay`.
- Likely safe ops: `Slice color channel, ReduceSum, triangular MatMul, bool And/Not/Or, channel-wise Concat`.
- Static ONNX risk: medium.
- Existing repo/probe relationship: task070-specific proven.
- NeuroGolf candidates from current reports: task070 positive; task279/task196/task332 were candidates but task279 rejected; scan found no new high-ROI hits.

### row/column masks

- Count: `325` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00d62c1b training/00dbd492 training/08ed6ac7 training/0b17323b training/0d3d703e training/11852cab training/1190bc91 training/11dc524f`.
- Likely NeuroGolf ONNX template: `row_col_mask_intersection, rectangle_border, outside_bbox_overlay`.
- Likely safe ops: `ReduceSum rows/cols, Greater, MatMul outer products, And/Or/Not, Concat`.
- Static ONNX risk: medium.
- Existing repo/probe relationship: partial via bbox machinery.
- NeuroGolf candidates from current reports: task112 task126 task171 task196 task323.

### line drawing / connect markers

- Count: `74` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00d62c1b training/0b17323b training/17b80ad2 training/18286ef8 training/22233c11 training/22eb0ac0 training/253bf280 training/25d487eb`.
- Likely NeuroGolf ONNX template: `line_draw_extend, marker_line_completion`.
- Likely safe ops: `ReduceSum marker rows/cols, interval masks via MatMul, And/Or, Concat`.
- Static ONNX risk: medium/high.
- Existing repo/probe relationship: diagnostic/partial.
- NeuroGolf candidates from current reports: task118 rejected; task126 possible; line diagnostics risky.

### panel/separator logic

- Count: `1053` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/007bbfb7 training/009d5c81 training/00d62c1b training/00dbd492 training/017c7c7b training/025d127b training/03560426 training/045e512c`.
- Likely NeuroGolf ONNX template: `panel_compare, separator_grid_compression`.
- Likely safe ops: `Slice panels, Equal/Greater, And/Or/Not, Pad/Concat`.
- Static ONNX risk: low/medium.
- Existing repo/probe relationship: implemented.
- NeuroGolf candidates from current reports: task006 task026 task072 task144 task318 task386.

### symmetry/mirror

- Count: `54` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/0a938d79 training/137f0df0 training/14b8e18c training/17b866bd training/1bfc4729 training/22168020 training/22208ba4 training/253bf280`.
- Likely NeuroGolf ONNX template: `symmetry_completion, symmetry_copy`.
- Likely safe ops: `Gather, Slice, Pad, Where/Or`.
- Static ONNX risk: low but low upside.
- Existing repo/probe relationship: implemented / explored.
- NeuroGolf candidates from current reports: task150 task155 task179 task241; near-floor/no gain.

### crop/object extraction

- Count: `268` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/0520fde7 training/0a1d4ef5 training/0b148d64 training/0bb8deee training/0c9aba6e training/1190e5a7 training/12997ef3 training/137eaa0f`.
- Likely NeuroGolf ONNX template: `fixed_crop, object_bbox_crop, component_crop`.
- Likely safe ops: `Slice/Pad for fixed crop; bbox masks for dynamic boxes`.
- Static ONNX risk: medium/high.
- Existing repo/probe relationship: partial.
- NeuroGolf candidates from current reports: task038 task039 task014; component_crop pipelines.

### fill holes/enclosed regions

- Count: `476` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00d62c1b training/00dbd492 training/025d127b training/03560426 training/045e512c training/05269061 training/05a7bcf2 training/05f2a901`.
- Likely NeuroGolf ONNX template: `flood_fill_regions, fill_holes`.
- Likely safe ops: `fixed repeated Conv/MaxPool dilation, Sub/Mul/Concat`.
- Static ONNX risk: high.
- Existing repo/probe relationship: diagnostic/expensive.
- NeuroGolf candidates from current reports: task002 task251.

### periodic/tile continuation

- Count: `435` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00576224 training/007bbfb7 training/00d62c1b training/017c7c7b training/0520fde7 training/05269061 training/05f2a901 training/0692e18c`.
- Likely NeuroGolf ONNX template: `scale_repeat, simple_tiling, pattern_continuation`.
- Likely safe ops: `Tile, Gather, Slice, Pad, Reshape`.
- Static ONNX risk: medium.
- Existing repo/probe relationship: partial.
- NeuroGolf candidates from current reports: task001 task223 task307.

### object move/copy/translate

- Count: `675` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/045e512c training/05269061 training/05a7bcf2 training/0607ce86`.
- Likely NeuroGolf ONNX template: `object_translate, object_copy_paste`.
- Likely safe ops: `Slice/Pad/Gather for fixed displacement; bbox masks for dynamic`.
- Static ONNX risk: medium/high.
- Existing repo/probe relationship: partial/diagnostic.
- NeuroGolf candidates from current reports: task004 task037 task025 clusters.

### stencil/marker stamping

- Count: `232` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/00d62c1b training/00dbd492 training/0b17323b training/0e671a1a training/11852cab training/13f06aa5 training/14754a24 training/1478ab18`.
- Likely NeuroGolf ONNX template: `pattern3x3, marker_halo, stencil_stamp`.
- Likely safe ops: `fixed shifted masks or 3x3 Conv, Greater, And/Or, Concat`.
- Static ONNX risk: medium/high.
- Existing repo/probe relationship: partial.
- NeuroGolf candidates from current reports: task095 task258 marker/halo diagnostics.

### component size/shape/color logic

- Count: `773` ARC-AGI-2 tasks.
- Representative ARC-AGI-2 IDs: `training/009d5c81 training/00d62c1b training/00dbd492 training/025d127b training/03560426 training/045e512c training/05269061 training/05a7bcf2`.
- Likely NeuroGolf ONNX template: `component_recolor, largest_component, component_filter`.
- Likely safe ops: `fixed dilations/Conv or task-specific masks; true CC hard`.
- Static ONNX risk: high.
- Existing repo/probe relationship: diagnostic/hard.
- NeuroGolf candidates from current reports: task272 and irregular/component clusters.
