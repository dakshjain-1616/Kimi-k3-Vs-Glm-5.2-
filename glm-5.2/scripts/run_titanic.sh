#!/bin/bash
# Run the full Titanic ML workflow end-to-end.
# Usage: bash scripts/run_titanic.sh

set -e

echo "=========================================="
echo "MLForge — Titanic End-to-End Workflow"
echo "=========================================="

# Ensure we're in the project root
cd "$(dirname "$0")/.."

# Activate venv if present
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Step 1: Download dataset (if not present)
if [ ! -f "datasets/titanic.csv" ]; then
    echo "\n📥 Step 1: Downloading Titanic dataset..."
    python scripts/download_datasets.py --dataset titanic
else
    echo "\n✅ Step 1: Titanic dataset already exists"
fi

# Step 2: Train models
echo "\n🚂 Step 2: Training models..."
python -m mlforge train --config configs/examples/titanic.yaml

# Step 3: List saved models
echo "\n📋 Step 3: Saved models..."
ls -la models/titanic/*/metadata.json 2>/dev/null || echo "No models found"

# Step 4: Compare models
echo "\n📊 Step 4: Comparing models..."
python -m mlforge compare --model-dir models/titanic

# Step 5: Get the latest model ID
LATEST_MODEL=$(ls -t models/titanic/ | head -1)
echo "\n🎯 Latest model: $LATEST_MODEL"

# Step 6: Evaluate
echo "\n📏 Step 6: Evaluating model..."
python -m mlforge evaluate \
    --model-id "$LATEST_MODEL" \
    --data datasets/titanic.csv \
    --model-dir models/titanic

# Step 7: Explain
echo "\n🔍 Step 7: Explaining model..."
python -m mlforge explain \
    --model-id "$LATEST_MODEL" \
    --data datasets/titanic.csv \
    --model-dir models/titanic

# Step 8: Predict
echo "\n🎯 Step 8: Making predictions..."
python -m mlforge predict \
    --model-id "$LATEST_MODEL" \
    --data datasets/titanic.csv \
    --model-dir models/titanic \
    --output predictions.json

echo "\n✅ Full workflow complete!"
echo "   Models:   models/titanic/"
echo "   Reports:  reports/titanic/"
echo "   Predictions: predictions.json"
