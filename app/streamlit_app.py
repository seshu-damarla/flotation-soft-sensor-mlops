"""Public Streamlit dashboard for replaying held-out soft-sensor results."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# streamlit_app.py is stored in PROJECT_ROOT/app/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_DIRECTORY = PROJECT_ROOT / "artifacts" / "production"

# These files are created by src/promote_model.py.
REPLAY_PATH = PRODUCTION_DIRECTORY / "test_replay.csv"
METRICS_PATH = PRODUCTION_DIRECTORY / "metrics.json"
METADATA_PATH = PRODUCTION_DIRECTORY / "model_metadata.json"
PROFILE_PATH = PRODUCTION_DIRECTORY / "training_feature_profile.json"


@st.cache_data
def load_json_file(path: Path) -> dict[str, Any]:
    """Load one JSON file and cache it between Streamlit reruns."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_replay_data(path: Path) -> pd.DataFrame:
    """Load the held-out prediction replay table."""

    replay = pd.read_csv(path)
    replay["Timestamp"] = pd.to_datetime(
        replay["Timestamp"],
        errors="coerce",
    )

    if replay["Timestamp"].isna().any():
        raise ValueError("Replay data contains invalid timestamps")

    return replay.sort_values("Timestamp").reset_index(drop=True)


def initialise_session_state() -> None:
    """Create replay state variables during the first app run."""

    if "replay_index" not in st.session_state:
        st.session_state.replay_index = 0

    if "is_playing" not in st.session_state:
        st.session_state.is_playing = False


def calculate_range_status(
    row: pd.Series,
    profile: dict[str, Any],
) -> tuple[str, list[str]]:
    """Compare current process inputs with simple training ranges."""

    violated_features: list[str] = []

    for feature_name, statistics in profile.get("features", {}).items():
        replay_column = f"Input | {feature_name}"

        # Ignore a feature when the replay file does not contain it.
        if replay_column not in row.index:
            continue

        value = float(row[replay_column])
        minimum = float(statistics["minimum"])
        maximum = float(statistics["maximum"])

        if value < minimum or value > maximum:
            violated_features.append(feature_name)

    if not violated_features:
        return "Within training ranges", violated_features

    return (
        f"Possible input drift: {len(violated_features)} range violation(s)",
        violated_features,
    )


def calculate_model_health(
    visible_data: pd.DataFrame,
    residual_column: str,
    reference_rmse: float,
    healthy_multiplier: float = 1.25,
    warning_multiplier: float = 1.75,
) -> tuple[str, float]:
    """Compare replay-window RMSE with the held-out reference RMSE."""

    residuals = visible_data[residual_column].astype(float)
    rolling_rmse = float(math.sqrt((residuals.pow(2)).mean()))

    # A few early rows are too small for a useful rolling assessment.
    if len(visible_data) < 10:
        return "Collecting replay observations", rolling_rmse

    if rolling_rmse <= reference_rmse * healthy_multiplier:
        return "Healthy", rolling_rmse

    if rolling_rmse <= reference_rmse * warning_multiplier:
        return "Warning", rolling_rmse

    return "Needs review", rolling_rmse


def create_actual_prediction_figure(
    visible_data: pd.DataFrame,
    timestamp_column: str,
    actual_column: str,
    predicted_column: str,
    title: str,
) -> go.Figure:
    """Create an interactive actual-versus-predicted chart."""

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=visible_data[timestamp_column],
            y=visible_data[actual_column],
            mode="lines",
            name="Actual",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=visible_data[timestamp_column],
            y=visible_data[predicted_column],
            mode="lines",
            name="Predicted",
        )
    )

    figure.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Concentrate value",
        legend_title="Series",
        height=430,
    )

    return figure


def create_error_figure(
    visible_data: pd.DataFrame,
    timestamp_column: str,
    error_column: str,
    title: str,
) -> go.Figure:
    """Create an interactive absolute-error chart."""

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=visible_data[timestamp_column],
            y=visible_data[error_column],
            mode="lines",
            name="Absolute error",
        )
    )

    figure.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Absolute error",
        height=300,
    )

    return figure


# Configure the browser tab and use the full page width.
st.set_page_config(
    page_title="Industrial Flotation Soft Sensor",
    page_icon="📈",
    layout="wide",
)

st.title("Industrial Flotation Soft Sensor")
st.caption(
    "Simulated real-time replay of held-out industrial process data. "
    "This is not a connection to a live operating plant."
)

# Stop with a useful setup message when promotion has not been run.
required_paths = [REPLAY_PATH, METRICS_PATH, METADATA_PATH, PROFILE_PATH]
missing_paths = [path for path in required_paths if not path.exists()]

if missing_paths:
    st.error("The promoted production bundle is incomplete.")
    st.write("Run the local pipeline in this order:")
    st.code(
        "python src/validate_data.py\n"
        "python src/prepare_sequences.py\n"
        "python src/train_lstm.py\n"
        "python src/evaluate_model.py\n"
        "python src/inference_smoke_test.py\n"
        "python src/promote_model.py",
        language="powershell",
    )
    st.write("Missing files:")
    for missing_path in missing_paths:
        st.write("-", missing_path)
    st.stop()

# Load the small public-dashboard files.
try:
    replay_data = load_replay_data(REPLAY_PATH)
    metrics = load_json_file(METRICS_PATH)
    metadata = load_json_file(METADATA_PATH)
    training_profile = load_json_file(PROFILE_PATH)
except Exception as error:
    st.exception(error)
    st.stop()

if replay_data.empty:
    st.error("The replay file contains no rows.")
    st.stop()

initialise_session_state()

# Keep the current index inside the valid table range.
st.session_state.replay_index = min(
    st.session_state.replay_index,
    len(replay_data) - 1,
)

# Sidebar controls change replay behavior without changing model results.
st.sidebar.header("Replay controls")

start_column, pause_column, reset_column = st.sidebar.columns(3)

if start_column.button("Start", use_container_width=True):
    st.session_state.is_playing = True

if pause_column.button("Pause", use_container_width=True):
    st.session_state.is_playing = False

if reset_column.button("Reset", use_container_width=True):
    st.session_state.is_playing = False
    st.session_state.replay_index = 0

replay_delay = st.sidebar.slider(
    "Seconds between rows",
    min_value=0.25,
    max_value=3.00,
    value=1.00,
    step=0.25,
)

# Build safe slider limits even when a tiny demonstration file is used.
minimum_window_rows = min(10, len(replay_data))
maximum_window_rows = max(
    minimum_window_rows,
    min(200, len(replay_data)),
)
default_window_rows = max(
    minimum_window_rows,
    min(60, len(replay_data)),
)

visible_window_rows = st.sidebar.slider(
    "Visible chart rows",
    min_value=minimum_window_rows,
    max_value=maximum_window_rows,
    value=default_window_rows,
    step=5 if maximum_window_rows >= 15 else 1,
)

target_choice = st.sidebar.radio(
    "Detailed chart target",
    options=["Iron concentrate", "Silica concentrate"],
)

# Map the friendly target choice to replay and metric fields.
if target_choice == "Iron concentrate":
    actual_column = "Actual Iron Concentrate"
    predicted_column = "Predicted Iron Concentrate"
    residual_column = "Iron Residual"
    error_column = "Iron Absolute Error"
    metric_key = "iron_concentrate"
else:
    actual_column = "Actual Silica Concentrate"
    predicted_column = "Predicted Silica Concentrate"
    residual_column = "Silica Residual"
    error_column = "Silica Absolute Error"
    metric_key = "silica_concentrate"

current_index = st.session_state.replay_index
current_row = replay_data.iloc[current_index]
window_start = max(0, current_index - visible_window_rows + 1)
visible_data = replay_data.iloc[window_start : current_index + 1]

# Show progress through the held-out test replay.
st.progress(
    (current_index + 1) / len(replay_data),
    text=f"Replay row {current_index + 1} of {len(replay_data)}",
)

st.subheader("Current soft-sensor values")

iron_actual = float(current_row["Actual Iron Concentrate"])
iron_predicted = float(current_row["Predicted Iron Concentrate"])
silica_actual = float(current_row["Actual Silica Concentrate"])
silica_predicted = float(current_row["Predicted Silica Concentrate"])

value_columns = st.columns(6)
value_columns[0].metric("Actual iron", f"{iron_actual:.3f}")
value_columns[1].metric(
    "Predicted iron",
    f"{iron_predicted:.3f}",
    delta=f"{iron_predicted - iron_actual:+.3f}",
    delta_color="inverse",
)
value_columns[2].metric(
    "Iron absolute error",
    f"{abs(iron_actual - iron_predicted):.3f}",
)
value_columns[3].metric("Actual silica", f"{silica_actual:.3f}")
value_columns[4].metric(
    "Predicted silica",
    f"{silica_predicted:.3f}",
    delta=f"{silica_predicted - silica_actual:+.3f}",
    delta_color="inverse",
)
value_columns[5].metric(
    "Silica absolute error",
    f"{abs(silica_actual - silica_predicted):.3f}",
)

st.caption(f"Current timestamp: {current_row['Timestamp']}")

# Create simple monitoring indicators from replay data and training ranges.
reference_rmse = float(metrics[metric_key]["rmse"])
monitoring_settings = metadata.get("monitoring", {})
health_window_rows = int(
    monitoring_settings.get("rolling_window_rows", 50)
)
health_data = visible_data.tail(health_window_rows)

health_status, rolling_rmse = calculate_model_health(
    visible_data=health_data,
    residual_column=residual_column,
    reference_rmse=reference_rmse,
    healthy_multiplier=float(
        monitoring_settings.get("healthy_rmse_multiplier", 1.25)
    ),
    warning_multiplier=float(
        monitoring_settings.get("warning_rmse_multiplier", 1.75)
    ),
)
range_status, violated_features = calculate_range_status(
    current_row,
    training_profile,
)

st.subheader("Model and input status")
status_columns = st.columns(4)
status_columns[0].metric("Replay model health", health_status)
status_columns[1].metric("Rolling RMSE", f"{rolling_rmse:.4f}")
status_columns[2].metric("Reference test RMSE", f"{reference_rmse:.4f}")
status_columns[3].metric("Input range status", range_status)

if violated_features:
    with st.expander("Process inputs outside training ranges"):
        for feature_name in violated_features:
            st.write("-", feature_name)

# Display the moving actual-versus-predicted chart.
st.plotly_chart(
    create_actual_prediction_figure(
        visible_data=visible_data,
        timestamp_column="Timestamp",
        actual_column=actual_column,
        predicted_column=predicted_column,
        title=f"Actual versus Predicted {target_choice}",
    ),
    use_container_width=True,
)

# Display a second chart focused on prediction error.
st.plotly_chart(
    create_error_figure(
        visible_data=visible_data,
        timestamp_column="Timestamp",
        error_column=error_column,
        title=f"Absolute Prediction Error: {target_choice}",
    ),
    use_container_width=True,
)

st.subheader("Held-out test performance")

performance_columns = st.columns(6)
performance_columns[0].metric(
    "Iron MAE",
    f"{metrics['iron_concentrate']['mae']:.4f}",
)
performance_columns[1].metric(
    "Iron RMSE",
    f"{metrics['iron_concentrate']['rmse']:.4f}",
)
performance_columns[2].metric(
    "Iron R²",
    f"{metrics['iron_concentrate']['r2']:.4f}",
)
performance_columns[3].metric(
    "Silica MAE",
    f"{metrics['silica_concentrate']['mae']:.4f}",
)
performance_columns[4].metric(
    "Silica RMSE",
    f"{metrics['silica_concentrate']['rmse']:.4f}",
)
performance_columns[5].metric(
    "Silica R²",
    f"{metrics['silica_concentrate']['r2']:.4f}",
)

st.subheader("Recent predictions")
recent_columns = [
    "Timestamp",
    "Actual Iron Concentrate",
    "Predicted Iron Concentrate",
    "Iron Absolute Error",
    "Actual Silica Concentrate",
    "Predicted Silica Concentrate",
    "Silica Absolute Error",
]
st.dataframe(
    visible_data[recent_columns].tail(10),
    use_container_width=True,
    hide_index=True,
)

with st.expander("Model lineage and deployment information"):
    st.write("**Model name:**", metadata.get("model_name", "Unknown"))
    st.write("**Model version:**", metadata.get("model_version", "Unknown"))
    st.write("**MLflow run ID:**", metadata.get("mlflow_run_id", "Unknown"))
    st.write("**Model type:**", metadata.get("model_type", "Unknown"))
    st.write("**LSTM units:**", metadata.get("lstm_units", "Unknown"))
    st.write("**Lookback hours:**", metadata.get("lookback_hours", "Unknown"))
    st.write(
        "**Prediction horizon hours:**",
        metadata.get("prediction_horizon_hours", "Unknown"),
    )
    st.write("**Public host:** Streamlit Community Cloud")
    st.write("**Local experiment tracking:** MLflow in Docker")
    st.write("**Kubernetes used in Approach 1:** No")
    st.info(
        "The public app replays predictions already generated on the held-out "
        "test split. It does not connect to the local MLflow server and does "
        "not retrain the model."
    )

# Advance one row after the page has been rendered.
if st.session_state.is_playing:
    if current_index < len(replay_data) - 1:
        time.sleep(replay_delay)
        st.session_state.replay_index += 1
        st.rerun()
    else:
        st.session_state.is_playing = False
        st.success("Replay completed.")
