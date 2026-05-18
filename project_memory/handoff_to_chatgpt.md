# NeuroGolf Handoff To ChatGPT

You are helping choose the next safe, task-specific NeuroGolf probe. Do not suggest Kaggle submission automation, protected zip overwrites, public archive blends, pipeline_search, or broad refactors.

## Current Best

- Score: `5744.16`
- Zip: `submissions/best_5744_16_submission.zip`
- SHA: `a0cdaa00209ac39fcb4edbdc42fe004a8153aca94ca6e1f030f9c4d081851186`
- Positive replacement: `task070` specific-color bbox/mask recolor, Kaggle-confirmed.

## What We Learned

- Local exact + strict validation is required but not sufficient.
- Public archive swaps and archive7 Function inlining failed real Kaggle despite local positives.
- `task166` all-nonzero bbox was local-positive but Kaggle-negative.
- Avoid connected components, flood fill, ambiguous object logic, and archive conversions unless explicitly asked.
- Prefer task070-like probes: specific marker-color bbox, source-only recolor, constant fill, bool one-hot output.

## Recent Rejected Probes

- `task166` scored `5744.09`: Kaggle public score below current protected best; do not promote all-nonzero bbox variant
- `task205` scored `5731.88`: Kaggle public score strongly below current protected best despite local exact+strict validation; deprioritize archive7 function inlining

## Top Candidate Queue

1. `task251`
   - Family: bbox_or_mask_singleton
   - Hypothesis: bbox_inside_overlay / 0->1 / inside_nonbg_bbox / filled_rectangle
   - Baseline cost: `119479`
   - Risk: high protected cost, filled_rectangle
   - Prompt type: confirm-first task-specific probe
2. `task002`
   - Family: bbox_or_mask_singleton
   - Hypothesis: bbox_inside_overlay / 0->4 / inside_nonbg_bbox / irregular
   - Baseline cost: `115926`
   - Risk: high protected cost, weak block
   - Prompt type: confirm-first task-specific probe
3. `task303`
   - Family: bbox_inside_overlay
   - Hypothesis: 0->2 inside bbox-like mask; confirm exact rule first
   - Baseline cost: `116710`
   - Risk: high: diagnostic broad label, needs Python confirmation
   - Prompt type: task-specific bbox/mask probe
4. `task381`
   - Family: bbox_inside_overlay
   - Hypothesis: 0->9 inside bbox-like mask; confirm exact rule first
   - Baseline cost: `91177`
   - Risk: high: diagnostic broad label, needs Python confirmation
   - Prompt type: task-specific bbox/mask probe
5. `task363`
   - Family: bbox_inside_overlay
   - Hypothesis: 0->2 inside bbox-like mask; confirm exact rule first
   - Baseline cost: `90241`
   - Risk: high: diagnostic broad label, needs Python confirmation
   - Prompt type: task-specific bbox/mask probe

## Exact Question

Pick exactly ONE next task-specific probe for Codex. Provide a short Codex prompt that starts with Python rule confirmation and includes stop conditions. The prompt must forbid submission, protected-best overwrites, pipeline_search, public archive replacements, broad search, and broad refactors.
