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
from typing import Any, Dict, Iterator, List, Set, Tuple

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


def _judge_submissions(sandbox_url: str, submissions: List[Dict[str, Any]], timeout: int) -> List[bool]:
    payload = {"type": "batch", "submissions": submissions}
    resp = requests.post(sandbox_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    results = body.get("results", [])
    if not isinstance(results, list):
        raise ValueError(f"Unexpected response: {body}")
    if len(results) != len(submissions):
        raise ValueError(f"Result length mismatch: {len(results)} != {len(submissions)}")
    return [bool(r.get("success", False)) for r in results]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Judge JSONL records by response + input_output via sandbox /judge/long-batch."
    )
    parser.add_argument("--sandbox-url", default="http://127.0.0.1:8005/judge/long-batch")
    parser.add_argument("--infile", type=Path, required=True, help="Input jsonl (or python-literal lines).")
    parser.add_argument("--out", type=Path, default=None, help="Output jsonl path.")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N rows (0 = all).")
    parser.add_argument(
        "--max-submissions-per-request",
        type=int,
        default=1024,
        help="Pack multiple records into each long-batch request for higher throughput.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds.")

    args = parser.parse_args()

    out_f = args.out.open("w", encoding="utf-8") if args.out else None
    processed = 0
    pending_submissions: List[Dict[str, Any]] = []
    pending_owner_ids: List[str] = []
    pending_records: Dict[str, Dict[str, Any]] = {}

    def _emit(rec: Dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        if out_f:
            out_f.write(line + "\n")
            out_f.flush()
        else:
            print(line)

    def _mark_error(rec: Dict[str, Any], err: str) -> None:
        rec["exec_reward"] = 0.0
        rec["all_cases_passed"] = False
        rec["passed_cases"] = 0
        rec["total_cases"] = 0
        rec["error"] = err

    def _finalize_and_emit(rec: Dict[str, Any]) -> None:
        if "error" not in rec:
            total = rec["total_cases"]
            passed = rec["passed_cases"]
            pass_rate = (passed / total) if total > 0 else 0.0
            # rec["exec_reward"] = 5.0 * pass_rate
            rec["exec_reward"] = pass_rate
            rec["all_cases_passed"] = (passed == total) and (total > 0)
        _emit(rec)

    def _flush_pending() -> None:
        nonlocal pending_submissions, pending_owner_ids
        if not pending_submissions:
            return
        owners_in_batch: Set[str] = set(pending_owner_ids)
        try:
            success_flags = _judge_submissions(args.sandbox_url, pending_submissions, args.timeout)
            for owner_id, ok in zip(pending_owner_ids, success_flags):
                if ok:
                    pending_records[owner_id]["passed_cases"] += 1
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            for owner_id in owners_in_batch:
                rec = pending_records[owner_id]
                if "error" not in rec:
                    _mark_error(rec, err)
        finally:
            for owner_id in owners_in_batch:
                rec = pending_records.pop(owner_id)
                _finalize_and_emit(rec)
            pending_submissions = []
            pending_owner_ids = []

    for rec in _iter_records(args.infile):
        if args.limit and processed >= args.limit:
            break
        processed += 1

        rid = str(rec.get("id", f"row-{processed}"))
        owner_id = f"{processed}:{rid}"
        out_rec: Dict[str, Any] = {
            "id": rid,
            "exec_reward": 0.0,
            "all_cases_passed": False,
            "passed_cases": 0,
            "total_cases": 0,
        }
        pending_records[owner_id] = out_rec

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
            if not submissions:
                raise ValueError("No submissions generated from input_output")
            out_rec["total_cases"] = len(submissions)
            pending_submissions.extend(submissions)
            pending_owner_ids.extend([owner_id] * len(submissions))
            if len(pending_submissions) >= args.max_submissions_per_request:
                _flush_pending()
        except Exception as e:
            _mark_error(out_rec, f"{type(e).__name__}: {e}")
            pending_records.pop(owner_id, None)
            _finalize_and_emit(out_rec)

    _flush_pending()

    if out_f:
        out_f.close()


if __name__ == "__main__":
    main()



"""
# 提升是边验证边写入
cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
python /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge_batch2.py \
  --infile /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times.jsonl \
  --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
  --max-submissions-per-request 100 \
  --out /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_sandbox.jsonl.jsonl
"""
