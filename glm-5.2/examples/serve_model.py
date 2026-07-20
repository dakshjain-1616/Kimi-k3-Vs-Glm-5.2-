"""Example: Serve a model via FastAPI and make predictions.

This script starts the MLForge FastAPI server and demonstrates
making predictions via HTTP requests.

Usage:
    python examples/serve_model.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import requests
import uvicorn


def main():
    # Start the server in a background thread
    import threading
    import os

    os.environ["MLFORGE_MODEL_DIR"] = "models/titanic"

    config = uvicorn.Config(
        "mlforge.serving.app:app",
        host="127.0.0.1",
        port=8001,
        log_level="warning",
    )
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server to start
    print("Starting MLForge serving API on port 8001...")
    time.sleep(3)

    base_url = "http://127.0.0.1:8001"

    try:
        # 1. Health check
        print("\n1. Health Check")
        r = requests.get(f"{base_url}/health")
        print(f"   Status: {r.status_code}")
        print(f"   Response: {r.json()}")

        # 2. List models
        print("\n2. List Available Models")
        r = requests.get(f"{base_url}/models")
        print(f"   Status: {r.status_code}")
        models = r.json()
        print(f"   Models found: {models['count']}")
        for m in models["models"][:3]:
            print(f"     - {m['model_id']} ({m['model_name']})")

        # 3. Make a prediction
        print("\n3. Make a Prediction")
        sample = {
            "pclass": 3,
            "sex": "male",
            "age": 22.0,
            "sibsp": 1,
            "parch": 0,
            "fare": 7.25,
            "embarked": "S",
            "class": "Third",
            "who": "man",
            "adult_male": True,
            "deck": None,
            "embark_town": "Southampton",
            "alive": "no",
            "alone": False,
        }
        r = requests.post(
            f"{base_url}/predict",
            json={"features": sample},
        )
        print(f"   Status: {r.status_code}")
        result = r.json()
        print(f"   Model: {result.get('model_id')}")
        print(f"   Task: {result.get('task_type')}")
        print(f"   Prediction: {result.get('predictions')}")
        print(f"   Probabilities: {result.get('probabilities')}")

        # 4. Batch prediction
        print("\n4. Batch Prediction")
        batch = [
            sample,
            {**sample, "sex": "female", "age": 30.0, "fare": 50.0, "pclass": 1},
        ]
        r = requests.post(
            f"{base_url}/predict",
            json={"features": batch},
        )
        print(f"   Status: {r.status_code}")
        result = r.json()
        print(f"   Predictions: {result.get('predictions')}")

        print("\n✅ All serving examples completed successfully!")

    except requests.ConnectionError:
        print("ERROR: Could not connect to server. Is it running?")
        sys.exit(1)
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
