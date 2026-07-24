#!/bin/bash
# Start the MLForge inference server in the background for testing.
set -e
cd "$(dirname "$0")/.."
source venv/bin/activate
export MLFORGE_BUNDLE="$(pwd)/models/titanic/$(cat models/titanic/latest)"
mkdir -p logs
nohup uvicorn mlforge.serving.app:app --host 127.0.0.1 --port 8017 > logs/serve_test.log 2>&1 &
echo $! > logs/serve_test.pid
echo "Server started (pid $(cat logs/serve_test.pid)) serving $MLFORGE_BUNDLE"
