# Examples

| File | Purpose |
|------|---------|
| `titanic_samples.json` | Two passenger records (list form) for `mlforge predict -i ...` |
| `titanic_samples_request.json` | Same records wrapped as a `/predict` HTTP request body |
| `train_and_predict.py` | Programmatic (non-CLI) train -> save -> load -> predict workflow |

## CLI workflow (verified end-to-end)

```bash
source venv/bin/activate

mlforge validate  --config configs/titanic.yaml
mlforge train     --config configs/titanic.yaml
mlforge compare   --config configs/titanic.yaml
mlforge evaluate  --config configs/titanic.yaml
mlforge explain   --config configs/titanic.yaml
mlforge predict   --config configs/titanic.yaml -i examples/titanic_samples.json --proba
mlforge serve     --config configs/titanic.yaml --port 8000
```

## Deployment workflow

```bash
cd docker
cp .env.example .env      # point MLFORGE_BUNDLE at a trained bundle
docker compose up --build
curl -X POST localhost:8000/predict \
     -H 'Content-Type: application/json' \
     -d @../examples/titanic_samples_request.json
```
