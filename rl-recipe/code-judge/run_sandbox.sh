cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge

nohup python /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge_batch2.py \
  --infile /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times.jsonl \
  --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
  --max-submissions-per-request 100 \
  --out /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_sandbox.jsonl.jsonl > run_sandbox.log 2>&1 &