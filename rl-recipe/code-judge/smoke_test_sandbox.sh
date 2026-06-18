#!/usr/bin/env bash
set -euo pipefail

# One-click smoke test for:
#   scripts/eval_xcoder_response_reward.py --backend sandbox
#
# It will:
# 1) create a tiny parquet task file (1 sample)
# 2) create a tiny responses jsonl (1 model response)
# 3) call eval_xcoder_response_reward.py with --sandbox-url
# 4) print output jsonl
#
# Usage:
#   bash scripts/smoke_test_eval_sandbox.sh
#   bash scripts/smoke_test_eval_sandbox.sh --sandbox-url http://127.0.0.1:8005/judge/long-batch

SANDBOX_URL="http://127.0.0.1:8005/judge/long-batch"
WORK_DIR="/tmp/xcoder_sandbox_smoke"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sandbox-url)
      SANDBOX_URL="$2"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,40p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

mkdir -p "${WORK_DIR}"
TASK_PARQUET="${WORK_DIR}/smoke_tasks.parquet"
RESP_JSONL="${WORK_DIR}/smoke_responses.jsonl"
OUT_JSONL="${WORK_DIR}/smoke_rewards.jsonl"

echo "[INFO] Generating minimal test data in ${WORK_DIR}"
python - <<'PY' "${TASK_PARQUET}" "${RESP_JSONL}"
import json
import sys
import pandas as pd

task_parquet = sys.argv[1]
resp_jsonl = sys.argv[2]

row = {
    "id": "smoke-1",
    "prompter_type": "other",
    "type": "stdin_stdout",
    "input_output": json.dumps({
        "inputs": ["2 5"],
        "outputs": ["7"]
    }),
}
pd.DataFrame([row]).to_parquet(task_parquet, index=False)

response = {
    "id": "smoke-1",
    "response": "<think>quick test</think><answer>```python\na,b=map(int,input().split())\nprint(a+b)\n```</answer><|endoftext|>"
}
with open(resp_jsonl, "w", encoding="utf-8") as f:
    f.write(json.dumps(response, ensure_ascii=False) + "\n")
PY

echo "[INFO] Running eval_xcoder_response_reward.py against ${SANDBOX_URL}"
python eval_xcoder_response_reward.py \
  --task-parquet "${TASK_PARQUET}" \
  --responses "${RESP_JSONL}" \
  --sandbox-url "${SANDBOX_URL}" \
  --out "${OUT_JSONL}"

echo "[INFO] Result:"
python - <<'PY' "${OUT_JSONL}"
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        print(json.dumps(obj, ensure_ascii=False, indent=2))
PY

echo "[OK] Smoke test finished."
