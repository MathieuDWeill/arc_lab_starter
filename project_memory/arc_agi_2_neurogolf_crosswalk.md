# ARC-AGI-2 to NeuroGolf Crosswalk

Cross-reference sources: `project_memory/arc_dsl_to_neurogolf_roadmap.md`, `positive_patterns.md`, `failed_paths.md`, `submissions/next_bbox_specific_source_candidates.csv`, and `submissions/task070_like_scan`.

## What ARC-AGI-2 Adds

- It confirms that row/column structure, periodic continuation, component/shape reasoning, recolor, fill, and line logic are common ARC abstractions.
- It does **not** change the NeuroGolf safety filter: only static, compact ONNX-friendly primitives matter.
- It reinforces using ARC primitives as DSL templates, not as task-ID replacements or public bundle sources.

## Probe-Aware Interpretation

- Positive: `task070` proves specific-color bbox/mask recolor can produce a real Kaggle gain.
- Negative: `task166` and `task279` show that broad bbox labels are not enough; exact rectangular mask semantics must be confirmed.
- Negative: symmetry completion is static-friendly but near-floor/no gain in current protected best.
- Negative: flood fill and connected components are common in ARC-AGI-2 but expensive/risky under static ONNX.
- Negative: public archive/function paths are unrelated to this corpus and remain deprioritized.

## Top 5 NeuroGolf Priorities

1. **Row/column mask intersections**: ARC-AGI-2 frequency is high, ops are static-friendly, and it generalizes the bbox machinery from `task070`. Candidate tasks: `task112`, `task126`, `task171`, `task196`, `task323`.
2. **Panel/separator boolean logic**: low/medium risk, already has an exporter family, and ARC-AGI-2 shows separator grids are a recurring abstraction. Candidate tasks: `task006`, `task026`, `task072`, `task144`, `task318`, `task386`.
3. **Specific-color bbox/mask recolor, but only after exact confirmation**: closest to task070, but the batch scan found no new high-ROI exact hits. Keep as a template, not the next broad family.
4. **Compact stencil/marker stamping without Conv-heavy graphs**: ARC-AGI-2 has marker/neighborhood patterns; use shifted masks rather than broad Conv where possible. Candidate tasks: `task095`, `task258`.
5. **Periodic/tile continuation**: common in ARC-AGI-2 and static-friendly for fixed repeats. Candidate tasks: `task001`, `task223`, `task307`; compare against protected cost before any probe.

## Recommendation

Do not chase flood fill or connected components next despite their ARC frequency. The best next NeuroGolf direction is **row/column mask intersections**, because it is static-ONNX-friendly, not disproven by previous probes, reuses the successful bbox-mask machinery, and has plausible candidates in weak blocks.
