# Streamlit Community Cloud Deployment

## Before deployment

Confirm all of the following locally:

```text
MLflow run completed
held-out evaluation completed
inference smoke test passed
pytest passed
model promotion completed
local Streamlit dashboard opened successfully
Docker dashboard image opened successfully
```

The public files must exist under:

```text
artifacts/production/
```

At minimum, the public replay dashboard needs:

```text
test_replay.csv
metrics.json
model_metadata.json
training_feature_profile.json
```

## GitHub preparation

1. Create a GitHub repository.
2. Commit the application, source code, tests, Docker files, and documentation.
3. Commit the approved files in `artifacts/production/` when publication is
   permitted.
4. Do not commit the original private CSV.
5. Do not commit `mlflow-local/`.
6. Do not commit passwords, tokens, or `.streamlit/secrets.toml`.

## Community Cloud setup

1. Sign in to Streamlit Community Cloud with GitHub.
2. Choose **Create app**.
3. Select the GitHub repository and branch.
4. Set the entrypoint to:

   ```text
   app/streamlit_app.py
   ```

5. Select Python 3.11 in advanced settings.
6. No secrets are required by the current replay dashboard.
7. Select a readable subdomain.
8. Deploy.

Community Cloud should use:

```text
app/requirements.txt
```

because it is beside the application entrypoint.

## Public verification

Open the URL in a private/incognito browser and confirm:

```text
page opens without your GitHub login
replay controls work
charts update
metrics match metrics.json
model version and MLflow run ID are visible
no local Windows path appears
no localhost connection is attempted
no confidential process information appears
```

## What the public app does not need

```text
Docker Desktop
local MLflow server
TensorFlow runtime
Kubernetes
AWS, Azure, or GCP account
running laptop
```

## Employer-facing wording

Use:

> Simulated real-time replay of held-out industrial process data.

Do not claim that the public app is connected to a live plant.
