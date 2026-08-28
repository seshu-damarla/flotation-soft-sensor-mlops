# Approach 1 Notebook Plan

## Goal

Create a public employer-facing Streamlit dashboard for an industrial flotation
soft sensor. Use local MLflow in Docker for experiment tracking. Use Docker to
test application portability. Do not use Kubernetes.

## Architecture

```text
LOCAL DEVELOPMENT

Industrial hourly CSV
        ->
validate_data.py
        ->
prepare_sequences.py
        ->
train_lstm.py
        ->
MLflow Tracking Server in local Docker
        ->
evaluate_model.py
        ->
promote_model.py
        ->
artifacts/production/
        ->
GitHub

PUBLIC DEMONSTRATION

GitHub
        ->
Streamlit Community Cloud
        ->
Public streamlit.app URL
        ->
Employer views held-out actual-versus-predicted replay
```

## Exact order

1. Place the hourly CSV in `data/`.
2. Create and activate a Python 3.11 virtual environment.
3. Install `requirements-training.txt`.
4. Start the local MLflow Docker service.
5. Run data validation.
6. Prepare chronological LSTM sequences.
7. Train the LSTM and log the run to MLflow.
8. Evaluate the held-out test split and log test results.
9. Run the inference smoke test.
10. Run all pytest tests.
11. Promote the approved run into `artifacts/production/`.
12. Run the Streamlit dashboard locally.
13. Build and test the Streamlit Docker image.
14. Commit the source code and promoted public bundle to GitHub.
15. Deploy `app/streamlit_app.py` on Streamlit Community Cloud.
16. Share the public URL, GitHub link, and demonstration video.

## Public dashboard wording

Always display:

> Simulated real-time replay of held-out industrial process data.

Do not describe the replay as live plant data.

## Model update cycle

```text
New run
 -> MLflow comparison
 -> evaluation acceptance
 -> promotion
 -> updated production bundle
 -> tests
 -> GitHub commit
 -> Community Cloud update
```

## Approach 1 boundary

Included:

```text
MLflow
Docker
GitHub Actions
Streamlit Community Cloud
public dashboard
```

Not included:

```text
Kubernetes
FastAPI
AWS
Azure
GCP
public MLflow server
live plant connection
```
