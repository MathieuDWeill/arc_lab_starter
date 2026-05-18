#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_DIR="submissions/local_agent_overnight"
PATCH_DIR="$OUT_DIR/patches"
PROMPT_FILE="$OUT_DIR/overnight_prompt.txt"
LOG_FILE="$OUT_DIR/aider_overnight.log"
LLM_LOG_FILE="$OUT_DIR/aider_llm_history.log"
CHAT_HISTORY_FILE="$OUT_DIR/aider_chat_history.md"
INPUT_HISTORY_FILE="$OUT_DIR/aider_input_history"
OLLAMA_LOG="$OUT_DIR/ollama.log"

mkdir -p "$OUT_DIR" "$PATCH_DIR"

if ! command -v ollama >/dev/null 2>&1; then
  cat <<'MSG'
Ollama is not installed.

Install it on macOS with one of:
  brew install ollama
  open https://ollama.com/download/mac

Then run:
  ollama serve
  ollama pull qwen2.5-coder:14b
  bash scripts/run_local_agent_overnight.sh
MSG
  exit 1
fi

if ! ollama list >/dev/null 2>&1; then
  echo "Starting local Ollama server..."
  (nohup ollama serve > "$OLLAMA_LOG" 2>&1 & echo $! > "$OUT_DIR/ollama.pid")
  sleep 5
fi

if ! ollama list >/dev/null 2>&1; then
  echo "Ollama is installed but the server is not responding."
  echo "Try in another terminal: ollama serve"
  exit 1
fi

if ollama list | awk '{print $1}' | grep -qx 'qwen2.5-coder:32b'; then
  MODEL="qwen2.5-coder:32b"
else
  MODEL="qwen2.5-coder:14b"
  if ! ollama list | awk '{print $1}' | grep -qx "$MODEL"; then
    echo "Pulling $MODEL. This can take a while..."
    ollama pull "$MODEL"
  fi
fi

if [[ -x ".aider-venv/bin/aider" ]]; then
  AIDER="./.aider-venv/bin/aider"
elif command -v aider >/dev/null 2>&1; then
  AIDER="$(command -v aider)"
else
  cat <<'MSG'
Aider is not installed.

Recommended local install:
  python3.11 -m venv .aider-venv
  ./.aider-venv/bin/python -m pip install -U pip setuptools wheel
  ./.aider-venv/bin/pip install -U aider-chat

Then rerun:
  bash scripts/run_local_agent_overnight.sh
MSG
  exit 1
fi

touch \
  "$OUT_DIR/failure_analysis.md" \
  "$OUT_DIR/family_clusters.md" \
  "$OUT_DIR/next_actions.md" \
  "$OUT_DIR/codex_prompt_tomorrow.txt"

cat > "$PROMPT_FILE" <<'PROMPT'
You are a local overnight ARC Lab research assistant.

Hard safety rules:
- Do NOT overwrite root submission.zip.
- Do NOT submit to Kaggle.
- Do NOT modify submissions/best_5743_35_submission.zip.
- Do NOT run pipeline_search.
- Do NOT generate ONNX.
- Do NOT run broad searches.
- Do NOT edit core solver files.
- Do NOT edit files outside submissions/local_agent_overnight/.
- If you want to propose code, write a patch/diff text under submissions/local_agent_overnight/patches/ only. Do not apply it.

Read the reports provided as read-only context. Analyze only.

Produce or update exactly these files:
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
- Treat archive replacement probes that lowered public score as rejected.
- Favor slow, isolated, high-confidence task families.
- Do not recommend multi-archive blending based on local score alone.
- Do not recommend micro-optimizations unless they have Kaggle-confirmed value.
- If evidence is thin, choose the least risky diagnostic family and say why.

Keep the final files concise, concrete, and useful for tomorrow's Codex session.
PROMPT

READ_ARGS=()
while IFS= read -r path; do
  [[ -f "$path" ]] && READ_ARGS+=(--read "$path")
done < <(
  {
    printf '%s\n' \
      "submissions/local_hunter_8h/progress.md" \
      "submissions/local_hunter_8h/candidates.csv" \
      "submissions/local_hunter_8h/rejected.csv" \
      "submissions/rule_coverage_report.csv" \
      "submissions/rule_coverage_summary.md" \
      "submissions/block_ablation/block_scores.md" \
      "submissions/kaggle_probe_results.md" \
      "submissions/multi_archive_summary.md" \
      "submissions/replacements.csv" \
      "submissions/replacement_probes/kaggle_probe_results.md" \
      "submissions/replacement_probes/kaggle_probe_results.csv"
    find submissions -maxdepth 1 -name 'archive*_comparison_vs_best.csv' -print 2>/dev/null
  } | awk '!seen[$0]++'
)

echo "Using model: ollama/$MODEL"
echo "Output dir: $OUT_DIR"
echo "Aider: $AIDER"
echo "Read-only reports: ${#READ_ARGS[@]} args"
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
  "${READ_ARGS[@]}" \
  "$OUT_DIR/failure_analysis.md" \
  "$OUT_DIR/family_clusters.md" \
  "$OUT_DIR/next_actions.md" \
  "$OUT_DIR/codex_prompt_tomorrow.txt" \
  2>&1 | tee "$LOG_FILE"

echo
echo "Local overnight analysis complete."
echo "Review:"
echo "  $OUT_DIR/failure_analysis.md"
echo "  $OUT_DIR/family_clusters.md"
echo "  $OUT_DIR/next_actions.md"
echo "  $OUT_DIR/codex_prompt_tomorrow.txt"
