cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6379
nohup python run_workers.py > worker.log 2>&1 &