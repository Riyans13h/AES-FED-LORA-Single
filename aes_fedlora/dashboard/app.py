"""Dependency-free AES-FedLoRA dashboard server.

Streamlit is optional and not required for this CPU environment. This module
serves a lightweight HTML dashboard using Python's standard library so the UI
can always run after experiments generate CSV/JSON/PNG outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import argparse
import html
import json
import logging
import os

import pandas as pd


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DashboardBuilder:
    """Build a static HTML dashboard from AES-FedLoRA result artifacts."""

    results_dir: Path = Path("aes_fedlora/results")
    logs_dir: Path = Path("aes_fedlora/logs")
    output_dir: Path = Path("aes_fedlora/results/ui")

    def build(self) -> Path:
        """Generate multi-page dashboard HTML and return the overview path."""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        pages = self._pages()
        for filename, title, body in pages:
            (self.output_dir / filename).write_text(
                self._page(title=title, body=body, active=filename),
                encoding="utf-8",
            )
        index_path = self.output_dir / "index.html"
        LOGGER.info("Generated dashboard at %s", index_path)
        return index_path

    def _pages(self) -> list[tuple[str, str, str]]:
        """Build all dashboard pages from current result artifacts."""

        metrics_history = self._read_csv_frame("experiments/metrics_history.csv")
        server_metrics = self._read_csv_frame("server_metrics.csv")
        benchmark = self._read_csv("benchmark_results.csv")
        ablation = self._read_csv("ablation_results.csv")
        sustainability = self._read_csv("sustainability_results.csv")
        aggregation = self._read_json("aggregation_stats.json")
        reconstruction = self._read_json("reconstruction_stats.json")
        server_state = self._read_json_from(self.logs_dir / "server_state.json")
        plots = sorted((self.results_dir / "plots").glob("*.png"))
        aggregation_plots = sorted((self.results_dir / "aggregation").glob("*.png"))
        reconstruction_plots = sorted((self.results_dir / "reconstruction").glob("*.png"))

        overview_body = f"""
    <section>
      <h2>Overall Training Result</h2>
      {self._summary_cards(metrics_history, sustainability)}
      <p class="note">This dashboard is regenerated from files in <code>aes_fedlora/results</code> and <code>aes_fedlora/logs</code>. After each new training run, refresh the page or restart the UI server to see the newest artifacts.</p>
    </section>
    <section>
      <h2>Latest Round Snapshot</h2>
      {self._latest_round_snapshot(metrics_history)}
    </section>
"""
        rounds_body = f"""
    <section>
      <h2>Per-Round Training Information</h2>
      {self._round_table(metrics_history)}
    </section>
    <section>
      <h2>What Happened Per Round</h2>
      {self._round_explanations(metrics_history)}
    </section>
    <section>
      <h2>Server Metrics</h2>
      {self._frame_to_html(server_metrics, "Missing server_metrics.csv")}
    </section>
    <section>
      <h2>Server State</h2>
      <pre>{json.dumps(server_state, indent=2)}</pre>
    </section>
"""
        sustainability_body = f"""
    <section>
      <h2>Sustainability</h2>
      {sustainability}
    </section>
    <section>
      <h2>Energy and Communication History</h2>
      <div class="grid">
        {self._image_tags(self._filter_plots(plots, ("energy", "communication", "carbon")))}
      </div>
    </section>
"""
        aggregation_body = f"""
    <section>
      <h2>Aggregation Stats</h2>
      <pre>{json.dumps(aggregation, indent=2)}</pre>
    </section>
    <section>
      <h2>Aggregation and Staleness Graphs</h2>
      <div class="grid">
        {self._image_tags(aggregation_plots)}
      </div>
    </section>
"""
        reconstruction_body = f"""
    <section>
      <h2>Reconstruction Stats</h2>
      <pre>{json.dumps(reconstruction, indent=2)[:5000]}</pre>
    </section>
    <section>
      <h2>SVD Reconstruction Graphs</h2>
      <div class="grid">
        {self._image_tags(reconstruction_plots)}
      </div>
    </section>
"""
        plots_body = f"""
    <section>
      <h2>Training Graphs</h2>
      <div class="grid">
        {self._image_tags(plots)}
      </div>
    </section>
    <section>
      <h2>Aggregation Graphs</h2>
      <div class="grid">
        {self._image_tags(aggregation_plots)}
      </div>
    </section>
    <section>
      <h2>Reconstruction Graphs</h2>
      <div class="grid">
        {self._image_tags(reconstruction_plots)}
      </div>
    </section>
"""
        reports_body = f"""
    <section>
      <h2>Benchmark Results</h2>
      {benchmark}
    </section>
    <section>
      <h2>Ablation Results</h2>
      {ablation}
    </section>
    <section>
      <h2>Final Report</h2>
      {self._markdown_report("final_report/final_report.md")}
    </section>
"""
        return [
            ("index.html", "Overview", overview_body),
            ("rounds.html", "Rounds", rounds_body),
            ("sustainability.html", "Sustainability", sustainability_body),
            ("aggregation.html", "Aggregation", aggregation_body),
            ("reconstruction.html", "Reconstruction", reconstruction_body),
            ("plots.html", "Plots", plots_body),
            ("reports.html", "Reports", reports_body),
        ]

    def _page(self, title: str, body: str, active: str) -> str:
        """Render one dashboard HTML page."""

        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AES-FedLoRA Dashboard - {title}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f6f7f9; color: #172033; }}
    header {{ background: #111827; color: white; padding: 18px 24px; }}
    nav {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
    nav a {{ color: #dbeafe; border: 1px solid #374151; border-radius: 6px; padding: 8px 10px; text-decoration: none; }}
    nav a.active {{ background: #2563eb; border-color: #2563eb; color: white; }}
    main {{ padding: 20px; max-width: 1200px; margin: 0 auto; }}
    section {{ background: white; border: 1px solid #dde1e7; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    h1, h2, h3 {{ margin: 0 0 12px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 8px; text-align: left; }}
    th {{ background: #eef2f7; }}
    pre {{ overflow: auto; background: #0f172a; color: #e5e7eb; padding: 12px; border-radius: 6px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
    .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .metric {{ border: 1px solid #dde1e7; border-radius: 8px; padding: 12px; background: #fafafa; }}
    .metric span {{ display: block; color: #64748b; font-size: 12px; margin-bottom: 6px; }}
    .metric strong {{ font-size: 22px; }}
    .note {{ background: #f8fafc; border-left: 4px solid #2563eb; padding: 12px; margin: 0; }}
    img {{ width: 100%; border: 1px solid #e5e7eb; border-radius: 6px; background: white; }}
    .muted {{ color: #64748b; }}
    .report {{ white-space: pre-wrap; line-height: 1.5; }}
  </style>
</head>
<body>
  <header>
    <h1>AES-FedLoRA Dashboard</h1>
    <div class="muted">CPU sequential federated LoRA fine-tuning results</div>
    {self._nav(active)}
  </header>
  <main>
    {body}
  </main>
</body>
</html>
"""

    @staticmethod
    def _nav(active: str) -> str:
        """Render dashboard page navigation."""

        pages = [
            ("index.html", "Overview"),
            ("rounds.html", "Rounds"),
            ("sustainability.html", "Sustainability"),
            ("aggregation.html", "Aggregation"),
            ("reconstruction.html", "Reconstruction"),
            ("plots.html", "Plots"),
            ("reports.html", "Reports"),
        ]
        links = [
            f"<a href='{filename}' class='active'>{label}</a>"
            if filename == active
            else f"<a href='{filename}'>{label}</a>"
            for filename, label in pages
        ]
        return f"<nav>{''.join(links)}</nav>"

    def _read_csv(self, filename: str) -> str:
        """Read a CSV file and return an HTML table."""

        return self._frame_to_html(
            self._read_csv_frame(filename),
            f"Missing {filename}",
        )

    def _read_csv_frame(self, filename: str) -> pd.DataFrame:
        """Read a CSV file into a DataFrame, returning an empty frame if absent."""

        path = self.results_dir / filename
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def _read_json(self, filename: str) -> Any:
        """Read JSON data if present."""

        path = self.results_dir / filename
        return self._read_json_from(path)

    @staticmethod
    def _read_json_from(path: Path) -> Any:
        """Read JSON data from an explicit path if present."""

        if not path.exists():
            return {"missing": str(path)}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _frame_to_html(frame: pd.DataFrame, missing_message: str) -> str:
        """Render a DataFrame as HTML or a missing-data message."""

        if frame.empty:
            return f"<p class='muted'>{missing_message}</p>"
        return frame.tail(20).to_html(index=False)

    def _summary_cards(self, metrics_history: pd.DataFrame, sustainability_html: str) -> str:
        """Render high-level final results and sustainability information."""

        if metrics_history.empty:
            return "<p class='muted'>No training metrics yet. Run training to populate overall results.</p>"

        latest = metrics_history.sort_values("round").iloc[-1]
        best_accuracy = metrics_history["accuracy"].max() if "accuracy" in metrics_history else None
        best_f1 = metrics_history["f1"].max() if "f1" in metrics_history else None
        cards = [
            ("Final Round", self._format_value(latest.get("round"))),
            ("Final Accuracy", self._format_value(latest.get("accuracy"))),
            ("Best Accuracy", self._format_value(best_accuracy)),
            ("Final Loss", self._format_value(latest.get("loss"))),
            ("Final F1", self._format_value(latest.get("f1"))),
            ("Avg Staleness", self._format_value(latest.get("staleness"))),
            ("Stale Updates", self._format_value(latest.get("stale_updates"))),
            ("Training Time", f"{self._format_value(latest.get('training_time'))} s"),
            ("Energy Estimate", self._format_value(latest.get("energy"))),
            ("Best F1", self._format_value(best_f1)),
        ]
        card_html = "\n".join(
            f"<div class='metric'><span>{label}</span><strong>{value}</strong></div>"
            for label, value in cards
        )
        return f"<div class='summary'>{card_html}</div><h3>Sustainability Table</h3>{sustainability_html}"

    def _round_table(self, metrics_history: pd.DataFrame) -> str:
        """Render the per-round metrics table with the most useful columns first."""

        if metrics_history.empty:
            return "<p class='muted'>No per-round data yet. Run training first.</p>"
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
        columns = [column for column in preferred if column in metrics_history.columns]
        return metrics_history[columns].sort_values("round").to_html(index=False)

    def _latest_round_snapshot(self, metrics_history: pd.DataFrame) -> str:
        """Render a compact snapshot of the latest available round."""

        if metrics_history.empty:
            return "<p class='muted'>No latest round yet. Run training first.</p>"
        latest = metrics_history.sort_values("round").iloc[-1]
        fields = [
            ("Round", "round"),
            ("Accuracy", "accuracy"),
            ("Loss", "loss"),
            ("F1", "f1"),
            ("Staleness", "staleness"),
            ("Queued Delays", "delayed_updates_queued"),
        ]
        cards = "\n".join(
            "<div class='metric'>"
            f"<span>{label}</span><strong>{self._format_value(latest.get(column))}</strong>"
            "</div>"
            for label, column in fields
        )
        return f"<div class='summary'>{cards}</div>"

    def _round_explanations(self, metrics_history: pd.DataFrame) -> str:
        """Explain round behavior in plain language from actual metrics."""

        if metrics_history.empty:
            return "<p class='muted'>No round events yet.</p>"

        rows: list[str] = []
        for _, row in metrics_history.sort_values("round").iterrows():
            stale = int(row.get("stale_updates", 0) or 0)
            queued = int(row.get("delayed_updates_queued", 0) or 0)
            staleness = self._format_value(row.get("staleness"))
            accuracy = self._format_value(row.get("accuracy"))
            loss = self._format_value(row.get("loss"))
            if stale > 0:
                event = (
                    f"server aggregated fresh plus previous-version updates; "
                    f"{stale} stale update(s) were used"
                )
            else:
                event = "server aggregated only fresh updates"
            if queued > 0:
                event += f"; {queued} client update(s) were queued for the next round"
            rows.append(
                "<li>"
                f"<strong>Round {self._format_value(row.get('round'))}</strong>: "
                f"accuracy {accuracy}, loss {loss}, average staleness {staleness}; {event}."
                "</li>"
            )
        return f"<ul>{''.join(rows)}</ul>"

    @staticmethod
    def _format_value(value: Any) -> str:
        """Format scalar values for compact dashboard display."""

        if value is None or pd.isna(value):
            return "N/A"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    @staticmethod
    def _filter_plots(paths: list[Path], keywords: tuple[str, ...]) -> list[Path]:
        """Return plots whose filenames contain any requested keyword."""

        return [
            path
            for path in paths
            if any(keyword in path.name.lower() for keyword in keywords)
        ]

    def _markdown_report(self, filename: str) -> str:
        """Render a generated Markdown report as escaped preformatted text."""

        path = self.results_dir / filename
        if not path.exists():
            return f"<p class='muted'>Missing {filename}</p>"
        return f"<div class='report'>{html.escape(path.read_text(encoding='utf-8'))}</div>"

    def _image_tags(self, paths: list[Path]) -> str:
        """Render image tags with relative paths from dashboard output."""

        tags: list[str] = []
        for path in paths:
            rel = os.path.relpath(path, self.output_dir)
            tags.append(f"<figure><img src='{rel}' alt='{path.name}'><figcaption>{path.name}</figcaption></figure>")
        return "\n".join(tags) if tags else "<p class='muted'>No plots found yet.</p>"


def main() -> None:
    """Build and serve the dashboard."""

    parser = argparse.ArgumentParser(description="Serve AES-FedLoRA dashboard")
    parser.add_argument("--results-dir", type=Path, default=Path("aes_fedlora/results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    builder = DashboardBuilder(results_dir=args.results_dir)
    index_path = builder.build()
    os.chdir(index_path.parent)

    server = ThreadingHTTPServer((args.host, args.port), SimpleHTTPRequestHandler)
    print(f"AES-FedLoRA dashboard running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
