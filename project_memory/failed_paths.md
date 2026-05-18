# Failed Paths

- Public archive local-cost swaps are unreliable; archive8 blend and isolated archive probes regressed.
- archive7 raw probe scored `1128.42`; custom `golf` domain/function models are not Kaggle-safe as submitted.
- archive7 `task205` Function inlining passed local exact + strict but scored `5731.88`; deprioritize archive7 conversions.
- `task166` all-nonzero bbox fill passed local exact + strict but scored `5744.09`; avoid all-nonzero bbox variants unless exceptionally compelling.
- `task118` was rejected before ONNX: changes require ambiguous object/line grouping, not a simple bbox recolor.
- local_hunter fixed families found no replacements.
- symmetry_completion was near-floor or no gain.
- broad bbox_inside_overlay had no reusable exact low-risk variant.
- full dedupe candidate regressed to `5743.35`.
