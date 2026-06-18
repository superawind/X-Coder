## 第一步：第一额终端，启动 redis
 docker run -p 6379:6379 --rm --name test-redis  redis:alpine

## 第二部：requirement.txt 等包安装完成后，在一个终端执行如下 API
cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6379
uvicorn app.main:app --host 0.0.0.0 --port 8005 --workers 4 --limit-max-requests 1000

## 第三步：在另一个终端启动 Worker
cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6379
python run_workers.py

## 第四步，生成 response 后，在起一个终端，执行sandbox 过滤脚本
## 生成 response ，在原始数据基础上，增加一个 response 字段，生成后，执行 /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge_batch2.py
<!-- cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
python /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge/simple_sanbox_judge_batch2.py \
  --infile /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times.jsonl \
  --sandbox-url "http://127.0.0.1:8005/judge/long-batch" \
  --max-submissions-per-request 100 \
  --out /mnt/code/zhaoxudong03/zxd_datas/X-Coder/xcoder_train_modified_swift_122b_distill_1times_sandbox.jsonl.jsonl -->