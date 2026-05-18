#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_DIR="submissions/local_agent_overnight"
PATCH_DIR="$OUT_DIR/patches"
BRIEF="$OUT_DIR/agent_brief.md"
PROMPT_FILE="$OUT_DIR/small_context_prompt.txt"
LOG_FILE="$OUT_DIR/aider_small_context.log"
LLM_LOG_FILE="$OUT_DIR/aider_small_context_llm_history.log"
CHAT_HISTORY_FILE="$OUT_DIR/aider_small_context_chat_history.md"
INPUT_HISTORY_FILE="$OUT_DIR/aider_small_context_input_history"
OLLAMA_LOG="$OUT_DIR/ollama_small_context.log"

mkdir -p "$OUT_DIR" "$PATCH_DIR"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN="./.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

"$PYTHON_BIN" scripts/prepare_local_agent_brief.py

if ! command -v ollama >/dev/null 2>&1; then
  cat <<'MSG'
Ollama is not installed.

Install on macOS with:
  brew install ollama

or:
  open https://ollama.com/download/mac
MSG
  exit 1
fi

if ! ollama list >/dev/null 2>&1; then
  echo "Starting local Ollama server..."
  (nohup ollama serve > "$OLLAMA_LOG" 2>&1 & echo $! > "$OUT_DIR/ollama_small_context.pid")
  sleep 5
fi

if ! ollama list >/dev/null 2>&1; then
  echo "Ollama is installed but not responding."
  echo "Run this in another terminal, then retry:"
  echo "  ollama serve"
  exit 1
fi

MODEL="qwen2.5-coder:14b"
if ! ollama list | awk '{print $1}' | grep -qx "$MODEL"; then
  echo "Pulling $MODEL..."
  ollama pull "$MODEL"
fi

if [[ -x ".aider-venv/bin/aider" ]]; then
  AIDER="./.aider-venv/bin/aider"
elif command -v aider >/dev/null 2>&1; then
  AIDER="$(command -v aider)"
else
  cat <<'MSG'
Aider is not installed.

Recommended install:
  python3.11 -m venv .aider-venv
  ./.aider-venv/bin/python -m pip install -U pip setuptools wheel
  ./.aider-venv/bin/pip install -U aider-chat
MSG
  exit 1
fi

touch \
  "$OUT_DIR/failure_analysis.md" \
  "$OUT_DIR/family_clusters.md" \
  "$OUT_DIR/next_actions.md" \
  "$OUT_DIR/codex_prompt_tomorrow.txt"

cat > "$PROMPT_FILE" <<'PROMPT'
You are a local small-context ARC Lab research assistant.

Read only the compact brief provided as read-only context. Do not ask for more files.

Hard safety rules:
- Do NOT overwrite root submission.zip.
- Do NOT modify submissions/best_5743_35_submission.zip.
- Do NOT submit to Kaggle.
- Do NOT run Kaggle commands.
- Do NOT run pipeline_search.
- Do NOT generate ONNX.
- Do NOT edit solver code.
- Do NOT edit files outside submissions/local_agent_overnight/.
- If you propose code, write only a patch/diff text file under submissions/local_agent_overnight/patches/. Do not apply it.

Write or update exactly these files:
1. submissions/local_agent_overnight/failure_analysis.md
   - top rejection reasons
   - why local candidates failed
   - tasks repeatedly appearing as high priority
   - weak blocks
   - families likely missing

2. submissions/local_agent_overnight/family_clusters.md
   - group top tasks by symbolic family
   - include likely ONNX ops
   - include risk and expected gain

3. submissions/local_agent_overnight/next_actions.md
   - recommend exactly ONE family to implement next
   - list exact task ids
   - explain why this family is better than other options
   - include stop conditions

4. submissions/local_agent_overnight/codex_prompt_tomorrow.txt
   - a short prompt for Codex to implement only the chosen family
   - include file scope, validation steps, and stop conditions

Decision discipline:
- Prefer Kaggle-confirmed evidence over local oracle estimates.
- Do not recommend public-bundle blends or public-model swaps based on local score.
- Avoid broad refactors, broad search, and micro-optimizations.
- Recommend one slow, isolated, high-confidence symbolic family.
PROMPT

echo "Using model: ollama/$MODEL"
echo "Brief: $BRIEF ($(wc -w < "$BRIEF" | tr -d ' ') words, $(wc -c < "$BRIEF" | tr -d ' ') bytes)"
echo "Output dir: $OUT_DIR"
echo "Aider: $AIDER"
echo

export AIDER_ANALYTICS=false
export OLLAMA_API_BASE="${OLLAMA_API_BASE:-http://127.0.0.1:11434}"

"$AIDER" \
  --model "ollama/$MODEL" \
  --no-auto-commits \
  --no-dirty-commits \
  --no-auto-lint \
  --no-auto-test \
  --no-suggest-shell-commands \
  --no-show-model-warnings \
  --no-check-model-accepts-settings \
  --no-analytics \
  --yes-always \
  --input-history-file "$INPUT_HISTORY_FILE" \
  --chat-history-file "$CHAT_HISTORY_FILE" \
  --llm-history-file "$LLM_LOG_FILE" \
  --message-file "$PROMPT_FILE" \
  --read "$BRIEF" \
  "$OUT_DIR/failure_analysis.md" \
  "$OUT_DIR/family_clusters.md" \
  "$OUT_DIR/next_actions.md" \
  "$OUT_DIR/codex_prompt_tomorrow.txt" \
  2>&1 | tee "$LOG_FILE"

echo
echo "Small-context local analysis complete."
echo "Review:"
echo "  $OUT_DIR/failure_analysis.md"
echo "  $OUT_DIR/family_clusters.md"
echo "  $OUT_DIR/next_actions.md"
echo "  $OUT_DIR/codex_prompt_tomorrow.txt"
