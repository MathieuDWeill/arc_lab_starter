# NeuroGolf Project Memory Workflow

This directory is a deterministic workflow memory layer. It is not model self-training. It records what happened, ranks safer next candidates, and prepares compact handoffs.

Hard rules:

- Do not submit to Kaggle automatically.
- Do not overwrite `submission.zip` automatically.
- Do not overwrite protected best zips.
- Do not run `pipeline_search` automatically.
- Do not promote any candidate unless a Kaggle probe improves the protected score.
- Treat local exact + strict validation as necessary but not sufficient.

Workflow:

1. `python scripts/update_project_memory.py`
2. `python scripts/rank_next_candidates.py`
3. `python scripts/prepare_chatgpt_handoff.py`
4. Paste `project_memory/handoff_to_chatgpt.md` into ChatGPT.
5. Paste ChatGPT’s answer into `project_memory/handoff_from_chatgpt.md`.
6. `python scripts/apply_chatgpt_handoff.py`
7. Give `project_memory/prompts/next_codex_prompt.txt` to Codex only if the recommendation is safe and narrow.

Manual probe helper:

```bash
python scripts/create_safe_probe_from_candidate.py \
  --task-id taskXYZ \
  --candidate-onnx path/to/candidate.onnx
```

The helper writes under `submissions/probes_manual/`, validates the full 400-model zip, and never submits or promotes.
