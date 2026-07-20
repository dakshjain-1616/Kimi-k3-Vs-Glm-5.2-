#!/usr/bin/env bash
# End-to-end example: train on Titanic, predict, and serve.
set -euo pipefail
cd "$(dirname "$0")/.."

source venv/bin/activate

# Ensure Titanic dataset exists
if [ ! -f datasets/titanic.csv ]; then
  python -c "import seaborn as sns; sns.load_dataset('titanic').to_csv('datasets/titanic.csv', index=False)"
fi

automl train --config configs/titanic.yaml
automl predict --model models/best_model.joblib --input datasets/titanic.csv --output predictions.csv || true
echo "Done. Serve with: automl serve --model models/best_model.joblib --port 8000"
