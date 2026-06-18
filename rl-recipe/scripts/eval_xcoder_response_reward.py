#!/usr/bin/env python3
"""
Score X-Coder RL style code completions with the same rules as training:

- **Exec reward** (default): `CodeExecutionRewardManager.process_batch` → HTTP batch
  sandbox at `reward_model.url` (same as PPO training).
- **Format reward**: `CodeExecutionRewardManager.calculate_format_reward` (think/answer/code tags).

Input
-----
- **Task parquet(s)**: same columns as RL training (e.g. `id`, `prompter_type`, `selected_uts`,
  `input_output`, `type`, ...).
- **Responses JSONL**: one JSON object per line, must include task `id` and model text in one of:
  `response` | `completion` | `model_output` | `model_gene`.

Usage (from repo `rl-recipe/`):

  python scripts/eval_xcoder_response_reward.py \\
    --task-parquet syn_rl_data/xcoder_data/sorted_by_passrate/part_0000.parquet \\
    --responses my_rollouts.jsonl \\
    --sandbox-url http://127.0.0.1:8005/judge/long-batch \\
    --out rewards.jsonl

Local OJ (no sandbox; uses `verl.utils.reward_score.our_code`, best-effort for stdin/stdout + livecodebench):

  python scripts/eval_xcoder_response_reward.py \\
    --task-parquet ... \\
    --responses ... \\
    --backend local \\
    --out rewards.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

# Make `import verl` work when run as `python scripts/eval_xcoder_response_reward.py`
_RL_RECIPE_ROOT = Path(__file__).resolve().parents[1]
if str(_RL_RECIPE_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_RECIPE_ROOT))

from verl.workers.reward_manager.code_execution import (  # noqa: E402
    CodeExecutionRewardManager,
    REWARD_CE,
    REWARD_NON_ANSWER,
)
from verl.utils.reward_score import our_code  # noqa: E402


def _jsonl_iter(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e


def _response_text(row: Dict[str, Any]) -> str:
    for k in ("response", "completion", "model_output", "model_gene"):
        if k in row and row[k] is not None:
            return str(row[k])
    raise KeyError(f"Need one of response/completion/model_output/model_gene in row keys={list(row.keys())}")


def _normalize_sample_row(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Convert pandas/numpy scalars to Python types for json.loads / logic."""
    out: Dict[str, Any] = {}
    for k, v in sample.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, bytes):
            v = v.decode("utf-8", errors="replace")
        out[k] = v
    return out


def _resolve_task_id(mgr: CodeExecutionRewardManager, raw_id: Any) -> Any:
    if raw_id in mgr.id_to_infos:
        return raw_id
    s = str(raw_id)
    if s in mgr.id_to_infos:
        return s
    try:
        as_int = int(raw_id)
        if as_int in mgr.id_to_infos:
            return as_int
    except (TypeError, ValueError):
        pass
    raise KeyError(f"Task id {raw_id!r} not found in parquet index (proxy_id=id).")


def _build_local_in_outs(sample: Dict[str, Any]) -> dict:
    """
    Build `in_outs` dict for `our_code.testing_util.run_test` / `check_correctness`.
    Supported: `prompter_type == livecodebench` (via selected_uts), else stdin_stdout dict in input_output.
    """
    pt = sample.get("prompter_type")
    if pt == "livecodebench":
        selected_uts = sample["selected_uts"]
        if isinstance(selected_uts, str):
            selected_uts = json.loads(selected_uts)
        input_output = selected_uts["input_output"]
        if isinstance(input_output, str):
            input_output = json.loads(input_output)
        return {
            "inputs": list(input_output["inputs"]),
            "outputs": list(input_output["outputs"]),
            "fn_name": input_output.get("fn_name"),
        }

    if pt == "leetcode":
        raise ValueError(
            "Local backend does not support prompter_type=leetcode (needs sandbox assertion strings). "
            "Use --backend sandbox with --sandbox-url."
        )

    io = sample.get("input_output")
    if isinstance(io, str):
        io = json.loads(io)
    if not isinstance(io, dict):
        raise ValueError(f"Unexpected input_output type {type(io)} for local backend")
    if sample.get("type") != "stdin_stdout":
        raise ValueError(
            f"Local backend only supports type=stdin_stdout or livecodebench; got type={sample.get('type')!r}"
        )
    return {"inputs": list(io["inputs"]), "outputs": list(io["outputs"]), "fn_name": io.get("fn_name")}


def _extract_code_for_local(
    mgr: CodeExecutionRewardManager, response: str
) -> Tuple[Optional[str], str]:
    """Mirror `process_batch` code extraction; returns (code_or_none, status)."""
    if mgr.config.actor_rollout_ref.model.distilled:
        answer = response
        code_block = mgr.sanitize(answer, extract_last=True).strip()
    else:
        answer_pattern = r"<answer>(.*?)</answer>"
        matches = list(re.finditer(answer_pattern, response, re.DOTALL))
        if not matches:
            return None, "no_answer_tag"
        answer = matches[-1].group(1).strip()
        code_block = mgr.sanitize(answer).strip()

    code_block = mgr.sanitize(answer).strip()
    if "\x00" in code_block:
        code_block = code_block.replace("\x00", "")
    if mgr.check_ce(code_block):
        return None, "syntax_error"
    if not code_block:
        return None, "empty_code"
    return code_block, "ok"


def _local_exec_reward(mgr: CodeExecutionRewardManager, response: str, sample: Dict[str, Any]) -> float:
    code, status = _extract_code_for_local(mgr, response)
    if code is None:
        return float(REWARD_NON_ANSWER if status == "no_answer_tag" else REWARD_CE)

    in_outs = _build_local_in_outs(sample)
    completion = f"```python\n{code}\n```"
    success, _meta = our_code.compute_score(completion, in_outs, continuous=True)
    if isinstance(success, bool):
        return 5.0 if success else 0.0
    return float(5.0 * float(success))


def _build_config(sandbox_url: str, distilled: bool) -> Any:
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model=SimpleNamespace(distilled=distilled)),
        reward_model=SimpleNamespace(url=sandbox_url),
    )


def _dummy_tokenizer():
    class _T:
        def decode(self, *_args, **_kwargs):
            return ""

    return _T()


def main() -> None:
    ap = argparse.ArgumentParser(description="X-Coder RL code reward checker (format + exec).")
    ap.add_argument(
        "--task-parquet",
        nargs="+",
        required=True,
        help="One or more task parquet files (same schema as training, indexed by id).",
    )
    ap.add_argument("--responses", type=Path, required=True, help="JSONL with id + response text.")
    ap.add_argument("--out", type=Path, help="Write one JSON result per input line (JSONL).")
    ap.add_argument(
        "--backend",
        choices=("sandbox", "local"),
        default="sandbox",
        help="sandbox: HTTP batch OJ (training-default). local: our_code multiprocess checker (no sandbox).",
    )
    ap.add_argument(
        "--sandbox-url",
        default="",
        help="Required when --backend sandbox: same URL as trainer `reward_model.url`.",
    )
    ap.add_argument(
        "--distilled",
        action="store_true",
        help="If set, matches distilled model path (code from last ``` block; format reward disabled in training).",
    )
    ap.add_argument(
        "--run-all-cases",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to test up to 10 sampled cases per problem (same default as CodeExecutionRewardManager).",
    )
    ap.add_argument("--limit", type=int, default=0, help="Only score first N rows (0 = all).")
    args = ap.parse_args()

    if args.backend == "sandbox" and not args.sandbox_url.strip():
        ap.error("--sandbox-url is required when --backend sandbox")

    sandbox_url = args.sandbox_url.strip() or "http://127.0.0.1:1"
    config = _build_config(sandbox_url, distilled=args.distilled)
    parquet_files: List[Union[str, Path]] = [Path(p) for p in args.task_parquet]

    mgr = CodeExecutionRewardManager(
        config,
        parquet_files,
        _dummy_tokenizer(),
        num_examine=0,
        run_all_cases=args.run_all_cases,
    )

    out_f = args.out.open("w", encoding="utf-8") if args.out else None
    n = 0
    for row in _jsonl_iter(args.responses):
        if args.limit and n >= args.limit:
            break
        n += 1
        raw_id = row["id"]
        text = _response_text(row)
        try:
            tid = _resolve_task_id(mgr, raw_id)
            sample = _normalize_sample_row(dict(mgr.id_to_infos[tid]))
            fmt, dbg = mgr.calculate_format_reward(text)

            if args.backend == "sandbox":
                exec_r = float(mgr.process_batch([text], [sample])[0])
            else:
                exec_r = _local_exec_reward(mgr, text, sample)

            total = exec_r + float(fmt)
            rec = {
                "id": raw_id,
                "resolved_id": tid,
                "prompter_type": sample.get("prompter_type"),
                "exec_reward": exec_r,
                "format_reward": float(fmt),
                "total_reward": total,
                "training_full_exec": exec_r >= 5.0 - 1e-6,
                "format_ok": float(fmt) > 0,
                "backend": args.backend,
            }
        except Exception as e:
            rec = {
                "id": raw_id,
                "error": f"{type(e).__name__}: {e}",
                "backend": args.backend,
            }

        if out_f:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
        else:
            print(json.dumps(rec, ensure_ascii=False))

    if out_f:
        out_f.close()


if __name__ == "__main__":
    main()
