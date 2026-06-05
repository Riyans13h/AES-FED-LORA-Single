"""Dynamic Streamlit dashboard for AES-FedLoRA experiments.

The dashboard reads experiment artifacts directly from ``aes_fedlora/results``
and ``aes_fedlora/logs`` on every page render. When auto-refresh is enabled,
the browser reloads periodically so per-round metrics, graphs, energy, carbon,
aggregation, and reconstruction information update while training is running.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import subprocess
import time

import pandas as pd
import streamlit as st


RESULTS_DIR = Path("aes_fedlora/results")
LOGS_DIR = Path("aes_fedlora/logs")
READ_RETRIES = 3
READ_RETRY_SECONDS = 0.15


def main() -> None:
    """Run the AES-FedLoRA Streamlit dashboard."""

    st.set_page_config(
        page_title="AES-FedLoRA Dashboard",
        page_icon="AES",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _sidebar()

    page = st.sidebar.radio(
        "Page",
        [
            "Overview",
            "Rounds",
            "Sustainability",
            "Aggregation",
            "Reconstruction",
            "Plots",
            "Reports",
        ],
    )

    st.title("AES-FedLoRA Dashboard")
    st.caption("Live CPU sequential federated LoRA fine-tuning monitor")
    _artifact_warning()

    if page == "Overview":
        _overview_page()
    elif page == "Rounds":
        _rounds_page()
    elif page == "Sustainability":
        _sustainability_page()
    elif page == "Aggregation":
        _aggregation_page()
    elif page == "Reconstruction":
        _reconstruction_page()
    elif page == "Plots":
        _plots_page()
    else:
        _reports_page()


def _sidebar() -> None:
    """Render controls shared by all pages."""

    st.sidebar.header("Controls")
    status = _backend_status()
    st.sidebar.metric("Backend", "Running" if status["running"] else "Stopped")
    if status["running"]:
        st.sidebar.caption(status["command"])

    if st.sidebar.button("Refresh now"):
        st.rerun()

    refresh_seconds = st.sidebar.number_input(
        "Auto-refresh seconds",
        min_value=0,
        max_value=300,
        value=0,
        step=5,
        help="Set to 0 for manual refresh. Auto-refresh is used only when supported by your Streamlit version.",
    )
    if refresh_seconds > 0:
        autorefresh = getattr(st, "autorefresh", None)
        if callable(autorefresh):
            autorefresh(interval=int(refresh_seconds) * 1000, key="aes_fedlora_autorefresh")
        else:
            st.sidebar.info(
                "Your Streamlit version does not expose native auto-refresh. "
                "Use the Refresh now button for stable updates."
            )

    st.sidebar.markdown("**Artifact folders**")
    st.sidebar.code(f"{RESULTS_DIR}\n{LOGS_DIR}")
    st.sidebar.caption("The dashboard reads these files live on every refresh.")
    st.sidebar.checkbox(
        "Show early-stopping plots",
        value=False,
        key="show_early_stopping_plots",
        help="Disabled by default because these per-client plots can be noisy while training is running.",
    )


def _overview_page() -> None:
    """Show final/best metrics and latest round status."""

    metrics = _read_csv("experiments/metrics_history.csv")
    sustainability = _read_csv("sustainability_results.csv")
    server_state = _read_json(LOGS_DIR / "server_state.json")

    st.header("Overall Training Result")
    if metrics.empty:
        st.info("No training metrics yet. Start training to populate this page.")
    else:
        metrics = _clean_round_metrics(metrics)
        latest = metrics.sort_values("round").iloc[-1]
        columns = st.columns(5)
        columns[0].metric("Final Round", _format(latest.get("round")))
        columns[1].metric("Final Accuracy", _format(latest.get("accuracy")))
        columns[2].metric("Best Accuracy", _format(_safe_max(metrics, "accuracy")))
        columns[3].metric("Final Loss", _format(latest.get("loss")))
        columns[4].metric("Final F1", _format(latest.get("f1")))

        columns = st.columns(5)
        columns[0].metric("Avg Staleness", _format(latest.get("staleness")))
        columns[1].metric("Stale Updates", _format(latest.get("stale_updates")))
        columns[2].metric("Queued Updates", _format(latest.get("delayed_updates_queued")))
        columns[3].metric("Training Time", f"{_format(latest.get('training_time'))} s")
        columns[4].metric("Energy Estimate", _format(latest.get("energy")))

        st.subheader("Latest Round")
        st.dataframe(metrics.tail(1), use_container_width=True)

    st.subheader("Server State")
    st.json(server_state)

    st.subheader("Sustainability Snapshot")
    _show_frame(sustainability, "No sustainability results yet.")


def _rounds_page() -> None:
    """Show per-round metrics and plain-language round events."""

    metrics = _read_csv("experiments/metrics_history.csv")
    server_metrics = _read_csv("server_metrics.csv")

    st.header("Per-Round Training Information")
    if metrics.empty:
        st.info("No per-round data yet. Run training first.")
        return

    preferred = [
        "round",
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "staleness",
        "stale_updates",
        "delayed_updates_queued",
        "training_time",
        "energy",
        "communication",
    ]
    columns = [column for column in preferred if column in metrics.columns]
    metrics = _clean_round_metrics(metrics)
    round_frame = metrics[columns].sort_values("round")
    st.dataframe(round_frame, use_container_width=True)

    if {"round", "accuracy"}.issubset(metrics.columns):
        st.subheader("Round vs Accuracy")
        st.line_chart(metrics.sort_values("round").set_index("round")["accuracy"])
    if {"round", "loss"}.issubset(metrics.columns):
        st.subheader("Round vs Loss")
        st.line_chart(metrics.sort_values("round").set_index("round")["loss"])

    st.subheader("What Happened Per Round")
    for _, row in metrics.sort_values("round").iterrows():
        stale = int(row.get("stale_updates", 0) or 0)
        queued = int(row.get("delayed_updates_queued", 0) or 0)
        event = "server aggregated only fresh updates"
        if stale > 0:
            event = f"server used {stale} stale previous-version update(s)"
        if queued > 0:
            event += f"; {queued} update(s) queued for the next round"
        st.write(
            f"**Round {_format(row.get('round'))}:** "
            f"accuracy {_format(row.get('accuracy'))}, "
            f"loss {_format(row.get('loss'))}, "
            f"staleness {_format(row.get('staleness'))}; {event}."
        )

    st.subheader("Server Metrics")
    _show_frame(server_metrics, "No server metrics yet.")


def _sustainability_page() -> None:
    """Show energy, carbon, communication, and sustainability plots."""

    st.header("Sustainability")
    sustainability = _read_csv("sustainability_results.csv")
    _show_frame(sustainability, "No sustainability results yet.")

    st.subheader("Energy / Communication / Carbon Plots")
    _show_images(
        _filter_paths(
            sorted((RESULTS_DIR / "plots").glob("*.png")),
            ("energy", "communication", "carbon"),
        )
    )


def _aggregation_page() -> None:
    """Show async aggregation, staleness, and weighting details."""

    st.header("Aggregation and Staleness")
    aggregation = _read_json(RESULTS_DIR / "aggregation_stats.json")
    st.json(aggregation)

    st.subheader("Aggregation Graphs")
    _show_images(sorted((RESULTS_DIR / "aggregation").glob("*.png")))


def _reconstruction_page() -> None:
    """Show SVD reconstruction stats and graphs."""

    st.header("SVD Reconstruction")
    reconstruction = _read_json(RESULTS_DIR / "reconstruction_stats.json")
    st.json(reconstruction)

    st.subheader("Reconstruction Graphs")
    _show_images(sorted((RESULTS_DIR / "reconstruction").glob("*.png")))


def _plots_page() -> None:
    """Show all generated plots."""

    st.header("All Graphs")
    groups = {
        "Training Graphs": sorted((RESULTS_DIR / "plots").glob("*.png")),
        "Aggregation Graphs": sorted((RESULTS_DIR / "aggregation").glob("*.png")),
        "Reconstruction Graphs": sorted((RESULTS_DIR / "reconstruction").glob("*.png")),
    }
    if st.session_state.get("show_early_stopping_plots", False):
        groups["Early Stopping Graphs"] = sorted((RESULTS_DIR / "early_stopping").glob("*.png"))
    for title, paths in groups.items():
        st.subheader(title)
        _show_images(paths)


def _reports_page() -> None:
    """Show benchmark, ablation, and final report artifacts."""

    st.header("Reports")
    st.subheader("Benchmark Results")
    _show_frame(_read_csv("benchmark_results.csv"), "No benchmark results yet.")

    st.subheader("Ablation Results")
    _show_frame(_read_csv("ablation_results.csv"), "No ablation results yet.")

    st.subheader("Final Report")
    report_path = RESULTS_DIR / "final_report" / "final_report.md"
    report = _read_text(report_path)
    if report:
        st.markdown(report)
    else:
        st.info("No final report yet.")


def _read_csv(relative_path: str) -> pd.DataFrame:
    """Read a CSV artifact safely while the backend may be writing it."""

    path = RESULTS_DIR / relative_path
    if not path.exists():
        return pd.DataFrame()
    for attempt in range(READ_RETRIES):
        try:
            return pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            if attempt == READ_RETRIES - 1:
                st.warning(f"Could not read {relative_path}: {exc}")
                return pd.DataFrame()
            time.sleep(READ_RETRY_SECONDS)
    return pd.DataFrame()


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON artifact safely while the backend may be writing it."""

    if not path.exists():
        return {"missing": str(path)}
    for attempt in range(READ_RETRIES):
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            if attempt == READ_RETRIES - 1:
                return {"unavailable": str(path), "reason": str(exc)}
            time.sleep(READ_RETRY_SECONDS)
    return {"unavailable": str(path)}


def _read_text(path: Path) -> str:
    """Read text artifacts safely while the backend may be writing them."""

    if not path.exists():
        return ""
    for attempt in range(READ_RETRIES):
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            if attempt == READ_RETRIES - 1:
                st.warning(f"Could not read {path}: {exc}")
                return ""
            time.sleep(READ_RETRY_SECONDS)
    return ""


def _show_frame(frame: pd.DataFrame, empty_message: str) -> None:
    """Display a DataFrame or a helpful empty state."""

    if frame.empty:
        st.info(empty_message)
    else:
        st.dataframe(frame, use_container_width=True)


def _show_images(paths: list[Path]) -> None:
    """Display plot files in a responsive two-column layout."""

    valid_paths = [path for path in paths if path.exists() and path.stat().st_size > 0]
    if not valid_paths:
        st.info("No graphs generated yet.")
        return

    columns = st.columns(2)
    for index, path in enumerate(valid_paths):
        with columns[index % 2]:
            st.image(str(path), caption=path.name, use_container_width=True)


def _filter_paths(paths: list[Path], keywords: tuple[str, ...]) -> list[Path]:
    """Return paths whose names contain any keyword."""

    return [
        path
        for path in paths
        if any(keyword in path.name.lower() for keyword in keywords)
    ]


def _format(value: Any) -> str:
    """Format scalar values for dashboard display."""

    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _clean_round_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one sorted row per round with numeric columns normalized."""

    if frame.empty or "round" not in frame.columns:
        return frame
    cleaned = frame.copy()
    for column in cleaned.columns:
        converted = pd.to_numeric(cleaned[column], errors="coerce")
        if not converted.isna().all() or cleaned[column].isna().all():
            cleaned[column] = converted
    return (
        cleaned.sort_values("round")
        .drop_duplicates(subset=["round"], keep="last")
        .reset_index(drop=True)
    )


def _safe_max(frame: pd.DataFrame, column: str) -> Any:
    """Return a column max without raising if the column is absent."""

    if column not in frame or frame.empty:
        return None
    return frame[column].max()


def _artifact_warning() -> None:
    """Show a small status hint when the run has not produced metrics yet."""

    metrics_path = RESULTS_DIR / "experiments" / "metrics_history.csv"
    if not metrics_path.exists():
        st.info(
            "Training metrics are not available yet. The UI is stable and waiting "
            "for the backend to finish the first aggregation round."
        )


def _backend_status() -> dict[str, Any]:
    """Detect whether the AES-FedLoRA backend appears to be running."""

    try:
        result = subprocess.run(
            ["pgrep", "-af", "aes_fedlora.main"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return {"running": False, "command": "status unavailable"}

    lines = [
        line
        for line in result.stdout.splitlines()
        if "pgrep -af" not in line and "aes_fedlora.main" in line
    ]
    if not lines:
        return {"running": False, "command": "not running"}
    return {"running": True, "command": lines[0]}


if __name__ == "__main__":
    main()
