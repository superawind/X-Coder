#!/usr/bin/env python3
"""
Minimal X-Coder style exec checker without verl dependencies.

Input format (JSONL / Python-literal lines) follows your data style:
- model output field: `response`
- test cases field: `input_output` (contains `inputs` / `outputs`)

The script only checks execution correctness via sandbox `/judge/long-batch`
and outputs:
- exec_reward (5 * pass_rate)
- all_cases_passed
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import requests


def _iter_records(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                # Your sample file is Python-dict style (single quotes), not strict JSON.
                obj = ast.literal_eval(raw)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no}: record must be a dict/object.")
            yield obj


def _extract_code(answer: str) -> str:
    # Prefer the last fenced code block if present.
    blocks = re.findall(r"```(?:python)?\s*([\s\S]*?)\s*```", answer, flags=re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return answer.strip().strip("'").strip('"')


def _parse_input_output(raw_input_output: Any) -> Tuple[List[str], List[str]]:
    if raw_input_output is None:
        raise ValueError("Missing `input_output` field.")

    if isinstance(raw_input_output, str):
        io_data = json.loads(raw_input_output)
    elif isinstance(raw_input_output, dict):
        io_data = raw_input_output
    else:
        raise ValueError(f"Unsupported input_output type: {type(raw_input_output)}")

    inputs = io_data.get("inputs", io_data.get("input", []))
    outputs = io_data.get("outputs", io_data.get("output", []))
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise ValueError("input_output must contain list fields: inputs/outputs (or input/output)")
    if len(inputs) != len(outputs):
        raise ValueError(f"inputs/outputs length mismatch: {len(inputs)} vs {len(outputs)}")
    return [str(x) for x in inputs], [str(x) for x in outputs]


def _build_submissions(code: str, inputs: List[str], outputs: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "python",
            "solution": code,
            "input": inp,
            "expected_output": out,
        }
        for inp, out in zip(inputs, outputs)
    ]


def _judge_submissions(sandbox_url: str, submissions: List[Dict[str, Any]], timeout: int) -> Dict[str, Any]:
    payload = {"type": "batch", "submissions": submissions}
    resp = requests.post(sandbox_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    results = body.get("results", [])
    if not isinstance(results, list):
        raise ValueError(f"Unexpected response: {body}")

    success_cnt = sum(1 for r in results if bool(r.get("success", False)))
    total = len(results) if results else 1
    pass_rate = success_cnt / total
    return {
        # "exec_reward": 5.0 * pass_rate,
        "pass_rate": pass_rate,
        "all_cases_passed": success_cnt == len(results),
        "passed_cases": success_cnt,
        "total_cases": len(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Judge JSONL records by response + input_output via sandbox /judge/long-batch."
    )
    parser.add_argument("--sandbox-url", default="http://127.0.0.1:8005/judge/long-batch")
    parser.add_argument("--infile", type=Path, required=True, help="Input jsonl (or python-literal lines).")
    parser.add_argument("--out", type=Path, default=None, help="Output jsonl path.")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N rows (0 = all).")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds.")

    args = parser.parse_args()

    out_f = args.out.open("w", encoding="utf-8") if args.out else None
    processed = 0
    for rec in _iter_records(args.infile):
        if args.limit and processed >= args.limit:
            break
        processed += 1

        rid = rec.get("id", f"row-{processed}")
        try:
            answer = str(rec.get("response", "")).strip()
            if not answer:
                raise ValueError("Missing/empty `response` field")

            code = _extract_code(answer)
            if not code:
                raise ValueError("No executable code found in response")

            # Fast syntax screening before hitting sandbox.
            ast.parse(code)

            inputs, outputs = _parse_input_output(rec.get("input_output"))
            submissions = _build_submissions(code, inputs, outputs)
            judge_res = _judge_submissions(args.sandbox_url, submissions, args.timeout)

            out_rec = {
                "id": rid,
                **judge_res,
            }
        except Exception as e:
            out_rec = {
                "id": rid,
                "exec_reward": 0.0,
                "all_cases_passed": False,
                "passed_cases": 0,
                "total_cases": 0,
                "error": f"{type(e).__name__}: {e}",
            }

        line = json.dumps(out_rec, ensure_ascii=False)
        if out_f:
            out_f.write(line + "\n")
        else:
            print(line)

    if out_f:
        out_f.close()

# 直接在模型生成时判断，方便生成最大次数
def score_single(idx: int, model_gene: str, input_output: dict, limit: int = 0, timeout: int = 300, sandbox_url: str = "http://127.0.0.1:8005/judge/long-batch") -> bool:
    rid = idx
    answer = model_gene
    try:
        code = _extract_code(answer)
        if not code:
            raise ValueError("No executable code found in response")

        # Fast syntax screening before hitting sandbox.
        ast.parse(code)

        inputs, outputs = _parse_input_output(input_output)
        submissions = _build_submissions(code, inputs, outputs)
        judge_res = _judge_submissions(sandbox_url, submissions, timeout)

        out_rec = {
            "id": rid,
            **judge_res,
        }
    except Exception as e:
        out_rec = {
            "id": rid,
            "exec_reward": 0.0,
            "all_cases_passed": False,
            "passed_cases": 0,
            "total_cases": 0,
            "error": f"{type(e).__name__}: {e}",
        }


    return out_rec['all_cases_passed']
 


if __name__ == "__main__":
    # main()
    pass

"""
cd /Users/a58/Desktop/code/X-Coder-main/rl-recipe

python scripts/simple_sandbox_judge.py \
  --infile scripts/input_data.jsonl \
  --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
  --out /tmp/simple_exec_results.jsonl \
  --limit 1

python /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge.py \
    --infile /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_error_for_pred_buchong.jsonl \
    --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
    --out simple_exec_results.jsonl \
    --limit 1

python /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge.py \
    --infile /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_error_for_pred_buchong.jsonl \
    --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
    --out /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/simple_exec_results.jsonl 

# 去掉 limit 参数就是全部数据都过 验证，
"""