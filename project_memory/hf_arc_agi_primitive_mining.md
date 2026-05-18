# Hugging Face ARC-AGI Primitive Mining

Source: `multimodal-reasoning-lab/ARC-AGI` on Hugging Face. The dataset viewer exposes `Question`, `Text Reasoning Trace`, `Final Answer`, and image fields. This report mines the reasoning trace text only for primitive labels; it is not a NeuroGolf submission source.

Rows sampled: `200` from split `train` using the Hugging Face dataset viewer API. Fields inspected for availability: `Question`, `Text Reasoning Trace`, `Final Answer`; primitive counts use `Text Reasoning Trace` only to avoid counting matrix rows from answers. Snippets are paraphrased summaries, not copied traces.

## Counts by Primitive

| primitive | count | likely NeuroGolf family | risk | existing support | candidates |
|---|---:|---|---|---|---|
| periodic pattern | 179 | `scale_repeat, simple_tiling, pattern_continuation` | medium | partial | task001 task223 task307; periodic diagnostics |
| row/column logic | 166 | `row_col_mask_intersection, line/rectangle masks` | medium | partial | task126 task171 task196; bbox row/col machinery from task070 |
| component size/shape | 115 | `component_recolor, largest_component` | high | diagnostic/hard | task272, irregular/component clusters |
| recolor / color mapping | 101 | `global_recolor, local_recolor, bbox/mask recolor` | low/medium | yes | task070 positive; task095 task258 local; task276/task309 near-floor |
| fill holes / enclosed region | 92 | `flood_fill_regions, fill_holes` | high | diagnostic/expensive | task002 task251 |
| line drawing / connect | 83 | `line_draw_extend, marker_line_completion` | medium/high | diagnostic/partial | task118 rejected; task126 possible; line diagnostics remain risky |
| object move / copy / translate | 68 | `object_translate, object_copy_paste` | medium/high | partial/diagnostic | task004 task037 task025 object clusters |
| stencil / marker stamping | 49 | `pattern3x3, marker_halo, stencil_stamp` | medium/high | partial | task095 task258; marker/stamp candidates need cost control |
| symmetry / mirror | 32 | `symmetry_completion, symmetry_copy` | low but low upside | yes but near-floor | task150 task155 task179 task241; no current gain |
| object crop / object selection | 23 | `component_crop, object_bbox_crop, fixed_crop` | medium/high | partial | task038 task039 task014; component_crop pipelines |
| panel / grid / separator | 21 | `panel_compare, separator_grid_compression` | low/medium | yes | task006 task026 task072 task144 task318 task386 |
| bbox / bounding box | 12 | `bbox_specific_source_overlay, bbox_inside_overlay` | medium | partial/proven task-specific | task070 positive; task279 task196 task332 confirmation-first; task251 task090 task102 filled bbox |

## Primitive Notes

### bbox / bounding box

- Count in sample: `12` / `200`.
- Paraphrased examples: row 12: paraphrased bbox reasoning; row 69: paraphrased bbox reasoning; row 70: paraphrased bbox reasoning.
- Likely NeuroGolf family: `bbox_specific_source_overlay, bbox_inside_overlay`.
- Likely ONNX ops: `Slice, ReduceSum, Greater, fixed triangular MatMul, And/Or/Not, Concat`.
- Risk: medium.
- Existing repo support: partial/proven task-specific.
- Candidate NeuroGolf tasks: task070 positive; task279 task196 task332 confirmation-first; task251 task090 task102 filled bbox.
- Roadmap impact: strongest match to `task070`; prioritize specific-color bbox source, source-only recolor, constant fill; reject all-nonzero variants unless Kaggle probes prove otherwise.

### row/column logic

- Count in sample: `166` / `200`.
- Paraphrased examples: row 0: paraphrased row/column logic reasoning; row 1: paraphrased row/column logic reasoning; row 2: paraphrased row/column logic reasoning.
- Likely NeuroGolf family: `row_col_mask_intersection, line/rectangle masks`.
- Likely ONNX ops: `ReduceSum over rows/cols, Greater, MatMul outer products, And/Or`.
- Risk: medium.
- Existing repo support: partial.
- Candidate NeuroGolf tasks: task126 task171 task196; bbox row/col machinery from task070.
- Roadmap impact: reusable subprimitive for bbox masks, rectangle borders, panel separators, and row/column fills; static-friendly with reductions and fixed matrices.

### panel / grid / separator

- Count in sample: `21` / `200`.
- Paraphrased examples: row 3: paraphrased panel reasoning; row 8: paraphrased panel reasoning; row 18: paraphrased panel reasoning.
- Likely NeuroGolf family: `panel_compare, separator_grid_compression`.
- Likely ONNX ops: `Slice panels, Equal/Greater, And/Or/Not, Pad/Concat`.
- Risk: low/medium.
- Existing repo support: yes.
- Candidate NeuroGolf tasks: task006 task026 task072 task144 task318 task386.
- Roadmap impact: clean static ONNX with Slice plus boolean algebra; compare cost first because some baselines are near floor.

### stencil / marker stamping

- Count in sample: `49` / `200`.
- Paraphrased examples: row 0: paraphrased stencil reasoning; row 4: paraphrased stencil reasoning; row 5: paraphrased stencil reasoning.
- Likely NeuroGolf family: `pattern3x3, marker_halo, stencil_stamp`.
- Likely ONNX ops: `3x3 Conv or fixed shifted masks, Greater, And/Or, Concat`.
- Risk: medium/high.
- Existing repo support: partial.
- Candidate NeuroGolf tasks: task095 task258; marker/stamp candidates need cost control.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### periodic pattern

- Count in sample: `179` / `200`.
- Paraphrased examples: row 0: paraphrased periodic pattern reasoning; row 2: paraphrased periodic pattern reasoning; row 3: paraphrased periodic pattern reasoning.
- Likely NeuroGolf family: `scale_repeat, simple_tiling, pattern_continuation`.
- Likely ONNX ops: `Tile, Gather, Slice, Pad, Reshape`.
- Risk: medium.
- Existing repo support: partial.
- Candidate NeuroGolf tasks: task001 task223 task307; periodic diagnostics.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### line drawing / connect

- Count in sample: `83` / `200`.
- Paraphrased examples: row 0: paraphrased line drawing reasoning; row 2: paraphrased line drawing reasoning; row 5: paraphrased line drawing reasoning.
- Likely NeuroGolf family: `line_draw_extend, marker_line_completion`.
- Likely ONNX ops: `ReduceSum row/col markers, MatMul interval masks, And/Or, Concat`.
- Risk: medium/high.
- Existing repo support: diagnostic/partial.
- Candidate NeuroGolf tasks: task118 rejected; task126 possible; line diagnostics remain risky.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### object crop / object selection

- Count in sample: `23` / `200`.
- Paraphrased examples: row 23: paraphrased object crop reasoning; row 33: paraphrased object crop reasoning; row 35: paraphrased object crop reasoning.
- Likely NeuroGolf family: `component_crop, object_bbox_crop, fixed_crop`.
- Likely ONNX ops: `Slice/Pad for fixed windows; bbox masks for dynamic boxes`.
- Risk: medium/high.
- Existing repo support: partial.
- Candidate NeuroGolf tasks: task038 task039 task014; component_crop pipelines.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### object move / copy / translate

- Count in sample: `68` / `200`.
- Paraphrased examples: row 4: paraphrased object move reasoning; row 5: paraphrased object move reasoning; row 12: paraphrased object move reasoning.
- Likely NeuroGolf family: `object_translate, object_copy_paste`.
- Likely ONNX ops: `Slice/Pad/Gather for fixed displacement; bbox masks for dynamic`.
- Risk: medium/high.
- Existing repo support: partial/diagnostic.
- Candidate NeuroGolf tasks: task004 task037 task025 object clusters.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### recolor / color mapping

- Count in sample: `101` / `200`.
- Paraphrased examples: row 2: paraphrased recolor reasoning; row 6: paraphrased recolor reasoning; row 7: paraphrased recolor reasoning.
- Likely NeuroGolf family: `global_recolor, local_recolor, bbox/mask recolor`.
- Likely ONNX ops: `Gather or channel-wise And/Or/Concat; avoid heavy Conv where possible`.
- Risk: low/medium.
- Existing repo support: yes.
- Candidate NeuroGolf tasks: task070 positive; task095 task258 local; task276/task309 near-floor.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

### fill holes / enclosed region

- Count in sample: `92` / `200`.
- Paraphrased examples: row 0: paraphrased fill holes reasoning; row 2: paraphrased fill holes reasoning; row 4: paraphrased fill holes reasoning.
- Likely NeuroGolf family: `flood_fill_regions, fill_holes`.
- Likely ONNX ops: `fixed dilation via Conv/MaxPool repeated many times, Sub/Mul/Concat`.
- Risk: high.
- Existing repo support: diagnostic/expensive.
- Candidate NeuroGolf tasks: task002 task251.
- Roadmap impact: common ARC reasoning, but static no-loop flood fill is usually memory-heavy.

### component size/shape

- Count in sample: `115` / `200`.
- Paraphrased examples: row 0: paraphrased component size/shape reasoning; row 4: paraphrased component size/shape reasoning; row 5: paraphrased component size/shape reasoning.
- Likely NeuroGolf family: `component_recolor, largest_component`.
- Likely ONNX ops: `fixed dilations/Conv or task-specific masks; true CC is hard`.
- Risk: high.
- Existing repo support: diagnostic/hard.
- Candidate NeuroGolf tasks: task272, irregular/component clusters.
- Roadmap impact: common abstraction, but true connected components are hard under NeuroGolf constraints; prefer narrow task-specific masks.

### symmetry / mirror

- Count in sample: `32` / `200`.
- Paraphrased examples: row 0: paraphrased symmetry reasoning; row 16: paraphrased symmetry reasoning; row 17: paraphrased symmetry reasoning.
- Likely NeuroGolf family: `symmetry_completion, symmetry_copy`.
- Likely ONNX ops: `Gather, Slice, Pad, Where/Or for fill-only mirror`.
- Risk: low but low upside.
- Existing repo support: yes but near-floor.
- Candidate NeuroGolf tasks: task150 task155 task179 task241; no current gain.
- Roadmap impact: secondary unless an exact high-cost task appears in reports.

## Top 5 NeuroGolf Priorities

1. **Specific-color bbox/mask recolor**: inspect `task279` first, then `task196`; closest to Kaggle-positive `task070`, static with bool one-hot bbox mask.

2. **Row/column mask intersections**: support outside-bbox, rectangle border, and line-like masks via ReduceSum plus fixed matrices. Candidate tasks: `task112`, `task126`, `task171`, `task196`, `task323`.

3. **Panel/separator boolean logic**: low-risk Slice/Equal/And/Or family. Candidate tasks: `task006`, `task026`, `task072`, `task144`, `task318`, `task386`.

4. **Stencil / marker stamping with compact shifted masks**: useful if it avoids Conv-heavy intermediates. Candidate tasks: `task095`, `task258`, marker/halo diagnostics.

5. **Periodic pattern / tile continuation**: static for fixed-size repeats via Gather/Tile/Slice/Pad. Candidate tasks: `task001`, `task223`, `task307`.

## Recommendation

The HF sample supports the same conclusion as the local roadmap: ARC traces often discuss row/column structure, color changes, patterns, shapes, fills, and lines, but NeuroGolf should prioritize only primitives that export to tiny static ONNX. The next best action remains a confirmation-first `bbox_specific_source_overlay` probe, especially `task279`, because it resembles `task070` and avoids known failure modes: public archive swaps, Function wrappers, all-nonzero bbox fills, and true flood fill.
