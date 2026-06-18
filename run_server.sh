cd /datas/zxd/X-Coder-main/rl-recipe/code-judge
export REDIS_URI=redis://localhost:6388
nohup uvicorn app.main:app --host 0.0.0.0 --port 8005 --workers 4 --limit-max-requests 1000 > server.log 2>&1 &