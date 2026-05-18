# Decisions Log

## Protected best 5744.16

Promoted only after Kaggle confirmation: `task070` probe became the protected best. Root `submission.zip` should match `submissions/best_5744_16_submission.zip` during normal work.

## Kaggle probe task166 5744.09

- Message: `probe task166 nonzero bbox fill0to2 bool`
- Decision: `rejected`
- Reason: Kaggle public score below current protected best; do not promote all-nonzero bbox variant
- SHA: `a577f92e846877abe872465cbbccd918fdb026ffa7b56ec95147de2967ad76f8`

## Kaggle probe task205 5731.88

- Message: `probe task205 archive7 function inline`
- Decision: `rejected`
- Reason: Kaggle public score strongly below current protected best despite local exact+strict validation; deprioritize archive7 function inlining
- SHA: `0da839d1902dff39d78b5e63742ba6cbd25fa8e8f247b1995333e7d73635f0df`

## Kaggle probe archive11_blend 5800.55

- Message: `archive11 notebook rebuilt strict-fixed probe`
- Decision: `promoted`
- Reason: Kaggle public score improved strongly; promoted as protected best.
- SHA: `3172dbf7f691172137e7c32b677eb4f023d6ddd5595e4d3a14743a3a8de3ee7a`

## Kaggle probe task070 5801.37

- Message: `probe 5800 base plus old task070`
- Decision: `positive_not_promoted`
- Reason: Improved over 5800.55 but combined probe is better.
- SHA: `4f2261bdad9727c102bbdd7efc4f256f6ac4e7d089ccc9e70ccdc091456748f6`

## Kaggle probe task382 5800.71

- Message: `probe 5800 base plus old task382`
- Decision: `positive_not_promoted`
- Reason: Improved over 5800.55 but combined probe is better.
- SHA: `39cde5aa8e505d3efd664a0e402794e23cc26ccc118ff36925b8f31dfd06db00`

## Kaggle probe task070+task382 5801.53

- Message: `probe 5800 base plus old task070 task382`
- Decision: `promoted`
- Reason: Best confirmed Kaggle score; promoted as protected best.
- SHA: `eb7dec139a8e3fd0f069ffb1ed6745b96b64205684282b67acb03515f8973e18`

## Kaggle probe task303 5801.07

- Message: `probe task303 archive_8 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive8 task303 probe.
- SHA: `aeab95dc1d6a4fc2e03bdff1c50ef975cb25ef7d5e1b193f2a4b5dfeda3e2b54`

## Kaggle probe task280 5800.43

- Message: `probe task280 archive_8 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive8 task280 probe.
- SHA: `1a71c384a16dd4449b7681056ade1f365aae0146b83aea1e83bc0a9cc97f6a8e`

## Kaggle probe task002 5800.07

- Message: `probe task002 archive_8 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive8 task002 probe.
- SHA: `44bb15bfa26cf9ceb6c7448b3f558ffbb02f290c00522d16a4fd46ba00a1f5f4`

## Kaggle probe task092 5800.72

- Message: `probe task092 archive_3 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive3 task092 probe.
- SHA: `757bb67e4dc973f9d6fa3fc9e022d2171ecb9c5e40daf71e40074baf298d09e0`

## Kaggle probe task013 5800.07

- Message: `probe task013 archive_8 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive8 task013 probe.
- SHA: `548ba84a1c79839b28f3c77a40d7ec702aaced463682ba1adc07dddb633c2a2f`

## Kaggle probe task095 5798.36

- Message: `probe task095 archive_8 on 5801.53`
- Decision: `rejected`
- Reason: Kaggle public score below protected best; do not integrate archive8 task095 probe.
- SHA: `cb745b7f6743db2347393b7f3a85a09a6f7018182102804c69f05b1403fd4ed1`

## Kaggle probe foreign_strong_bundle_minus_task000_revert_task101 534.46

- Message: `foreign strong raw minus task000 revert task101`
- Decision: `rejected`
- Reason: Accepted by Kaggle after removing task000 and reverting task101, but public score catastrophically below protected best.
- SHA: `653624aef3b6350324a57434f5264b1d7debebe7f370fdb5fc8136bed7431b60`
