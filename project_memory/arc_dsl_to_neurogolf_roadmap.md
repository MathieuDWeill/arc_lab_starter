# ARC DSL to NeuroGolf ONNX Roadmap

This roadmap maps ARC-style symbolic primitives to NeuroGolf-safe static ONNX exporters. It is a planning artifact only: no code was changed, no search was run, and no submission zip was touched.

## ARC Guide Approach

Use ARC solving as a small discrete program search problem, not as model fitting:

1. Represent each candidate solution as a short DSL program over symbolic grid primitives.
2. Fit only the primitive parameters from train pairs: colors, masks, bbox source, marker color, crop window, direction, output fill.
3. Validate the exact Python DSL program on train + test + arc-gen before thinking about ONNX.
4. Export only programs whose semantics can be encoded as one static `[1,10,30,30] -> [1,10,30,30]` ONNX graph.
5. Compare against the protected best task ONNX by NeuroGolf cost, then build an isolated Kaggle probe before promotion.

The highest-ROI path is therefore not “more primitives everywhere”; it is: find a tiny ARC DSL primitive with a clear symbolic abstraction, map it to a low-memory static ONNX template, and test exactly one high-cost task at a time.

## Operating Constraints

- Target graph shape: one input and one output, static `[1,10,30,30]`.
- Avoid custom domains, Functions, dynamic shapes, `Loop`, `Scan`, `NonZero`, `Unique`, and `Compress`.
- Prefer graphs whose memory is dominated by a small number of `[1,10,30,30]` or bool `[1,1,30,30]` tensors.
- Kaggle-positive evidence beats local cost. Local exact + strict validation is necessary but not sufficient.
- Strong positive pattern: `task070`, specific-color bbox mask plus source-only recolor, bool one-hot channel reconstruction.
- Known bad pattern: public archive swaps / archive7 Function inlining / all-nonzero bbox like `task166` without Kaggle proof.

## DSL Abstraction Layers

| layer | purpose | safe NeuroGolf representation |
|---|---|---|
| Grid selectors | Find cells by color, nonzero, background, marker row/col, panel region | `Slice`, `Gather`, `Greater`, `Equal`/boolean algebra, fixed constants |
| Shape summaries | Convert selected cells into row/col occupancy, bbox extents, panel dimensions | `ReduceSum`, `Greater`, triangular fixed `MatMul`, fixed `Slice`/`Pad` |
| Mask constructors | Build inside bbox, outside bbox, border, line, panel comparison, local neighborhood masks | bool `And/Or/Not`, `Mul`, fixed kernels only when memory is acceptable |
| Grid transformers | Recolor, crop/pad, mirror, scale, tile, paste, line draw | channel-wise `Concat`, `Slice`, `Pad`, `Gather`, `Transpose`, limited `Tile` |
| Output compositor | Preserve original except changed cells; avoid dense intermediate tensors | bool one-hot channel reconstruction, preferably one single-channel change mask |

Good exporters keep all layers static and make the largest transient tensors unavoidable and few. Bad exporters simulate dynamic search with many broad Conv/MaxPool/CumSum-style intermediates.

## Program Search Template

For future local/ChatGPT/Codex work, each primitive should expose a deterministic search shape:

- `fit(train_pairs) -> params | reject`: infer colors, markers, bbox source, predicate, output fill, crop/window.
- `apply(input, params) -> output`: pure Python exact rule.
- `validate(task, params)`: train + test + arc-gen exact, no memorization.
- `export(params) -> onnx`: only if all shapes and constants are static.
- `score(candidate, protected_best_task)`: local cost/score comparison, then isolated Kaggle probe if promising.

Stop conditions: reject immediately if the Python rule needs true connected components, variable object identity, hidden flood-fill semantics, or public archive custom-domain behavior unless the task-specific gain is exceptional.

## Primitive Map

| ARC concept | NeuroGolf family name | likely ONNX ops | exporter difficulty | risk | existing repo support | candidate task ids from current reports | expected score potential |
|---|---|---|---|---|---|---|---|
| Recolor every cell by a global palette map | `global_recolor` | `Conv` 1x1 or `Gather` over channel axis | Low | Usually near cost floor; many candidates already not better | `arc_lab/rules/recolor.py`, `onnx_export/recolor.py` | near misses in local hunter, e.g. `task016`; already low-value | Low, often `<0.05` unless baseline is bad |
| Fixed crop / subset extraction | `fixed_crop`, `object_bbox_crop` when box is constant | `Slice`, `Pad`, maybe `Gather` | Low | Only works when crop window is fixed across train/test/arc-gen; many baselines already cheap | `rules/geometric.py`, `onnx_export/spatial.py` | crop-like clusters: `task038`, `task039`, `task014`; priority reports include crop/subset signatures | Medium if baseline uses Conv/large graph; otherwise low |
| Static flip / rotation / transpose | `flip_horizontal`, `flip_vertical`, `rot90/180/270`, `symmetry_full_canvas_direct` | `Gather`, `Transpose`, `Slice`, `Pad` | Low | Near-floor; often no gain over public best | `rules/geometric.py`, `onnx_export/spatial.py`; prior symmetry analysis | `task150`, `task155`, `task179`, `task241` were near-floor/no gain | Low; deprioritized |
| Same-size local conditional recolor | `adjacent_recolor`, `pattern_recolor`, `zero_marker_halo` | `Conv` with 3x3 kernels, `Greater`, `Equal`, `Cast`, `Mul`, `Add`, `Concat` | Medium | Conv activation memory can exceed baseline; local-positive can be Kaggle-negative | `rules/same_size.py`, `onnx_export/spatial.py`, auto_search generators | `task095`, `task258`; existing candidates were not Kaggle-promoted | Medium only if bool/channel reconstruction can avoid big Conv memory |
| Specific-color bbox source with source-only recolor inside bbox | `bbox_specific_source_overlay` | `Slice`, `ReduceSum`, triangular `MatMul`, `Greater`, bool `And/Not/Or`, channel-wise `Concat` | Medium | Must confirm exact source color and bbox source; avoid broad labels | Task-specific implementation proven for `task070`; generic family not yet safe | `task070` positive; possible future source-color candidates: `task279` (`1->8`), `task196` (`1->3`), `task332` (`5->3`) after confirmation | High per task when baseline cost `>50k`; `task070` real `+0.81` |
| All-nonzero bbox fill/recolor | `bbox_fill_nonzero_source_overlay` | same as bbox-specific, with valid-canvas/nonzero mask | Medium | Kaggle-negative on `task166` despite local positive; demote unless unusually compelling | `bbox_fill_zero_nonzero` exists but high cost; `task166` probe rejected | `task166`, `task276`, `task309` exact simple variants | Low/negative until proven; avoid as default |
| Broad inside-bbox overlay from diagnostics | `bbox_inside_overlay` | bbox mask plus task-specific predicate; maybe local masks | Medium/Hard | Reports are broad; many require hidden object/fill logic; exact predicate variety is large | Diagnostic reports and ad hoc task070/task166 probes | `task251`, `task002`, `task303`, `task381`, `task363`, `task105`, `task367`, `task191`, `task279`, `task335`, `task243`, `task196`, `task090` | High if exact simple predicate is found; otherwise false starts likely |
| Outside-bbox overlay | `bbox_outside_overlay` | bbox mask, `Not`, source/color masks, channel-wise `Concat` | Medium | Fewer hits; exact relation can be line/border, not whole outside mask | Diagnostic only | `task042`, `task112`, `task126`, `task248`, `task323` | Medium/high: family has high-cost tasks, likely exporter target `<=9k`; needs confirmation |
| Rectangle border / draw bounding rectangle | `draw_bbox_rectangle`, `rectangle_border` | row/col bbox vectors, edge masks, `Or`, channel-wise update | Medium | Border color and target mask may depend on object semantics | partial object rules; diagnostics list `rectangle_border` | `task171`, `task196`, `task126` has horizontal-line/outside-bbox hint | Medium; good if exact border-only |
| Flood fill enclosed holes / regions | `flood_fill_regions`, `fill_holes` | repeated `MaxPool`/`Conv` dilation for fixed iterations, `Sub`, `Mul`, `Concat` | Hard | Static no-loop flood fill needs many iterations and big activation memory; previous exports expensive | `rules/objects.py`, `onnx_export/spatial.py`, local_hunter diagnostics | `task002`, `task251` | Theoretical medium/high, practical risk high; current exporters too costly |
| Connected components / component size/shape recolor | `component_recolor`, `component_crop`, `largest_component` | hard without loops; possible fixed stencil or many dilations | Hard | True CC is difficult in static compact ONNX; can explode memory | diagnostic/search support; some narrow exporters | `task272`, component-related pipeline solves; many irregular tasks | Medium if narrowed to singleton/stencil; otherwise low ROI |
| Line draw / line extension between markers | `line_draw_extend`, `marker_line_completion` | row/col reductions, pairwise masks, `MatMul`, `CumSum`, `Where`/bool ops | Medium/Hard | Choosing marker pairs is often ambiguous; `task118` rejected for this reason | diagnostics in `auto_search.py`; not compact generic exporter | `task118` rejected; `task126` horizontal-line candidate; line-extension diagnostics | Medium but high false-start risk; start only with horizontal/vertical exact tasks |
| Panel comparison / two-panel mask logic | `panel_compare` | `Slice`, `Equal`, `Greater`, `And/Or/Not`, `Cast`, `Concat`, `Pad` | Low/Medium | Many baselines already near floor; compare cost before probe | `rules/panel_compare.py`, `onnx_export/spatial.py` | `task006`, `task026`, `task072`, `task144`, `task318`, `task386` | Low/medium; good only if baseline is expensive or invalid |
| Scale / nearest-neighbor magnification / tile repeat | `scale_repeat`, `simple_tiling` | `Tile`, `Gather`, `Reshape`, `Slice`, `Pad` | Low/Medium | `Tile` can have cost quirks; dynamic output sizes must be fixed per task | `rules/objects.py`, `onnx_export/spatial.py` | `task001`, `task223`, `task307`, resize clusters | Medium if replacing Conv fallback; otherwise low |
| Object translation / copy-paste | `object_translate`, `object_copy_paste` | fixed `Slice`/`Pad` if object box fixed; dynamic bbox requires bbox masks | Medium/Hard | Dynamic object selection and occlusion semantics are risky | partial `objects.py`; diagnostics | `task004`, `task037`, `task025`, irregular/object clusters | Medium for fixed boxes; low for dynamic components |
| Gravity / compaction | `gravity_compact` | prefix/rank matrices, `MatMul`, `CumSum`, `Gather`, channel masks | Hard | Static compaction is costly; exact semantics vary by obstacle/color | `rules/objects.py`, `onnx_export/spatial.py` | `task032`, `task078`, gravity diagnostics | Medium if simple no-obstacle shift; otherwise high risk |
| Crop/pad plus symmetry pipeline | `pad_symmetry_pipeline`, `component_crop_symmetry` | `Pad`, `Gather`, `Transpose`, bbox masks | Medium/Hard | Dynamic crop/bbox usually too expensive; near-floor symmetry gave no gain | support exists in `objects.py` and `spatial.py` | `task150`, `task155`, `task360`; prior diagnostics | Low currently; already explored with no promotion |
| Count objects to output pattern / histogram | `count_objects_pattern`, `frequency_map` | `ReduceSum`, comparisons to constants, fixed pattern `Mul/Add` | Medium | Counting connected components is hard; counting colors is easy but rare | diagnostics only | unsolved irregular/count-like clusters | Unknown; consider only after exact report evidence |

## Priority Notes

- The highest-value static ONNX shape remains bool one-hot reconstruction: build a single-channel mask, then only alter affected channels via `And/Or/Not/Concat`. This avoids full `[1,10,30,30]` patch tensors.
- `bbox_inside_overlay` remains the largest report family, but broad diagnostics are noisy. Every candidate must begin with Python rule confirmation and stop on ambiguity.
- Public archive models should not be used as primitive sources. Even standard Function inlining passed local strict checks and failed Kaggle badly.

## Top 5 Primitives To Implement Next

1. **Task-specific bbox source-color overlay (`bbox_specific_source_overlay`)**
   - Why: closest to `task070`, the only Kaggle-confirmed symbolic gain.
   - Best candidate style: source nonzero recolor inside a marker-color bbox, constant fill, all else preserved.
   - Candidate tasks: `task279`, `task196`, `task332`; also inspect high-cost queue items only if Python confirms a specific bbox source.
   - Expected ROI: high per successful task, roughly `+0.4` to `+1.0` when baseline cost is high.

2. **Filled-rectangle bbox/mask overlay (`bbox_inside_overlay` narrow filled rectangle variant)**
   - Why: current queue top has high-cost filled-rectangle diagnostics (`task251`, `task090`) and static mask construction may be compact.
   - Candidate tasks: `task251`, `task090`, `task102`.
   - Expected ROI: high if exact; stop if it is flood fill or connected components.

3. **Outside-bbox overlay / border-exclusion mask (`bbox_outside_overlay`)**
   - Why: fewer but cleaner tasks, high median baseline cost, same mask machinery as `task070`.
   - Candidate tasks: `task112`, `task126`, `task323`, `task042`.
   - Expected ROI: medium/high; `task126` may be line-like, so confirm first.

4. **Rectangle border drawing (`rectangle_border` / `draw_bbox_rectangle`)**
   - Why: static edge masks are cheaper than flood fill and often expressible with bbox row/col vectors.
   - Candidate tasks: `task171`, `task196`, `task126`.
   - Expected ROI: medium; good if exact border-only and baseline `>50k`.

5. **Panel comparison (`panel_compare`) only for expensive baselines**
   - Why: low-risk ONNX, already implemented, but many tasks are near floor.
   - Candidate tasks: `task006`, `task026`, `task072`, `task144`, `task318`, `task386` if any current protected baseline is still expensive.
   - Expected ROI: low/medium; use as a safe filler, not the main path to +10.

## Recommended Next Work Unit

Do not implement a generic exporter yet. Pick one candidate from the queue and run a Python confirmation pass first. The best next probe shape is still: exact bbox/mask/recolor, no connected components, no flood fill, no archive model, and an isolated one-task probe only after exact + strict + local cost improvement.
