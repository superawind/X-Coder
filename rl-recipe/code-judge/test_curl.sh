#!/usr/bin/env bash
set -euo pipefail

# Simple curl tester for code-judge service.
# Usage:
#   bash test_curl.sh
#   bash test_curl.sh --host 127.0.0.1 --port 8005 --endpoint judge/long-batch
#   bash test_curl.sh --endpoint judge

HOST="127.0.0.1"
PORT="8005"
ENDPOINT="judge/long-batch"
TIMEOUT="120"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --endpoint)
      ENDPOINT="$2"
      shift 2
      ;;
    --timeout)
      TIMEOUT="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

URL="http://${HOST}:${PORT}/${ENDPOINT}"
echo "[INFO] Testing URL: ${URL}"

if [[ "${ENDPOINT}" == "judge" ]]; then
  PAYLOAD='{
    "type":"python",
    "solution":"print(9)",
    "expected_output":"9"
  }'
else
  PAYLOAD='{
    "type":"batch",
    "submissions":[
      {
        "type":"python",
        "solution":"print(9)",
        "expected_output":"9"
      },
      {
        "type":"python",
        "solution":"a,b=map(int,input().split());print(a+b)",
        "input":"2 5",
        "expected_output":"7"
      }
    ]
  }'
fi

HTTP_CODE=$(
  curl -sS -m "${TIMEOUT}" -o /tmp/code_judge_resp.json -w "%{http_code}" \
    -X POST "${URL}" \
    -H "Content-Type: application/json" \
    -d "${PAYLOAD}"
)

echo "[INFO] HTTP status: ${HTTP_CODE}"
echo "[INFO] Response:"
python - <<'PY'
import json
from pathlib import Path

p = Path("/tmp/code_judge_resp.json")
txt = p.read_text(encoding="utf-8").strip()
if not txt:
    print("(empty response)")
else:
    try:
        print(json.dumps(json.loads(txt), ensure_ascii=False, indent=2))
    except Exception:
        print(txt)
PY

if [[ "${HTTP_CODE}" != "200" ]]; then
  echo "[ERROR] Non-200 response."
  exit 2
fi

echo "[OK] curl test finished."
