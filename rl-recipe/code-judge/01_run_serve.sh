cd /mnt/code/zhaoxudong03/RL/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6379
nohup uvicorn app.main:app --host 0.0.0.0 --port 8005 --workers 4 --limit-max-requests 1000 > serve.log 2>&1 &