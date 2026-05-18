# Positive Patterns

## task070 bbox/mask recolor

- Kaggle-confirmed improvement to `5744.16`.
- Specific bbox source color (`8`), source-only recolor (`1 -> 3`) inside full bbox.
- All other pixels preserved.
- Tiny bool one-hot output helped reduce memory and held up on Kaggle.
- Best next candidates should be close to this shape: specific marker color, constant fill, no connected components, no public archive dependency.
