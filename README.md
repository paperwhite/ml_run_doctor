# ML Run Doctor

A MVP for diagnosing failed ML training runs.

## What works now

- Upload one or more training-log CSV files
- Automatically detect epoch/step, train loss, validation loss, and metric columns
- Plot normalized metrics in the browser
- Compare experiments
- Detect likely overfitting
- Detect unstable or diverging runs
- Estimate convergence
- Suggest basic hyperparameter changes
- Answer: “Why did this experiment fail?”
- Rank configuration columns by their relationship with final validation performance

## Deliberate two-hour scope

The first version uses React/Next.js + FastAPI and in-memory analysis. PostgreSQL, Qdrant, MinIO, Kubernetes, Grafana, Prometheus, OpenTelemetry, TensorBoard event ingestion, and PyTorch checkpoint inspection belong in later milestones. Adding all of them immediately would create infrastructure without a convincing product demo.

## Expected CSV format

At minimum, include an epoch or step column and one numeric metric.

```csv
epoch,train_loss,val_loss,accuracy,learning_rate,batch_size
1,1.20,1.25,0.52,0.001,32
2,0.95,1.04,0.61,0.001,32
3,0.74,0.96,0.66,0.001,32
```

Column names are detected using common aliases such as `epoch`, `step`, `train_loss`, `val_loss`, `loss`, `accuracy`, `f1`, `lr`, and `learning_rate`.

## Start with Docker

```bash
docker compose up --build
```

Open:

- Frontend: http://localhost:3000
- FastAPI docs: http://localhost:8000/docs

## Start locally

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

## High-value next milestones

1. TensorBoard event-file parser using TensorBoard’s event accumulator.
2. PyTorch checkpoint metadata and tensor-stat inspection without executing arbitrary code.
3. PostgreSQL experiment persistence.
4. MinIO artifact storage.
5. XGBoost or LightGBM feature-importance model across many completed runs.
6. Qdrant retrieval over run summaries and previous failure explanations.
7. OpenTelemetry traces plus Prometheus metrics.
8. Kubernetes only after the Docker demo has real users.

## Safety note

Do not load untrusted PyTorch pickle checkpoints directly. A future checkpoint feature should prefer `safetensors` or restricted metadata extraction.
