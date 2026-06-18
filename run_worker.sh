cd /datas/zxd/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6388
nohup python run_workers.py > worker.log 2>&1 & 