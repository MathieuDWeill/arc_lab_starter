# Current NeuroGolf State

- Updated: `2026-05-18T10:52:40.430118+00:00`
- Protected best score: `5801.53`
- Protected best zip: `submissions/best_5801_53_submission.zip`
- Protected best SHA expected: `eb7dec139a8e3fd0f069ffb1ed6745b96b64205684282b67acb03515f8973e18`
- Protected best SHA actual: `eb7dec139a8e3fd0f069ffb1ed6745b96b64205684282b67acb03515f8973e18`
- Root `submission.zip` SHA: `eb7dec139a8e3fd0f069ffb1ed6745b96b64205684282b67acb03515f8973e18`
- Root matches protected: `True`
- Included positive replacements: `archive11 notebook strict-fixed blend, task070 old symbolic improvement reintroduced, task382 old symbolic improvement reintroduced, archive11 overrides: task191, task158, task182, task025, task387, task129, task150, task155, task322, task338, task364, task295, task216`

## Known Positive

- `task070`: specific marker-color bbox (`8`), recolor source `1 -> 3` inside bbox, bool one-hot output. Kaggle-confirmed best `5744.16`.

## Recent Kaggle Probes

| task | score | decision | message |
|---|---:|---|---|
| `task166` | 5744.09 | rejected | probe task166 nonzero bbox fill0to2 bool |
| `task205` | 5731.88 | rejected | probe task205 archive7 function inline |
| `archive11_blend` | 5800.55 | promoted | archive11 notebook rebuilt strict-fixed probe |
| `task070` | 5801.37 | positive_not_promoted | probe 5800 base plus old task070 |
| `task382` | 5800.71 | positive_not_promoted | probe 5800 base plus old task382 |
| `task070+task382` | 5801.53 | promoted | probe 5800 base plus old task070 task382 |
| `task303` | 5801.07 | rejected | probe task303 archive_8 on 5801.53 |
| `task280` | 5800.43 | rejected | probe task280 archive_8 on 5801.53 |
| `task002` | 5800.07 | rejected | probe task002 archive_8 on 5801.53 |
| `task092` | 5800.72 | rejected | probe task092 archive_3 on 5801.53 |
| `task013` | 5800.07 | rejected | probe task013 archive_8 on 5801.53 |
| `task095` | 5798.36 | rejected | probe task095 archive_8 on 5801.53 |
| `foreign_strong_bundle_minus_task000_revert_task101` | 534.46 | rejected | foreign strong raw minus task000 revert task101 |

## Safety Rules

- Do not submit to Kaggle automatically.
- Do not overwrite root submission.zip automatically.
- Do not overwrite protected best zips.
- Do not run pipeline_search automatically.
- Do not use public archive replacements without isolated Kaggle probes.
- Do not promote any candidate unless Kaggle probe improves score.
- Local exact + strict validation is necessary but not sufficient.
