"""
Remote TimeSeries.AI service commands for the AI4TS CLI.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from reprlib import repr as short_repr
from tempfile import mkdtemp

import click

from ..refusals import classified, shown
from .agent_contract import publish
from .json_output import cli_diagnostics


@click.group()
@click.option("--session-id", help="Use the session ID printed by service learn or service restore.")
def service(session_id):
    """Run remote TimeSeries.AI tasks and manage their sessions."""


_CSV_FILE = click.Path(exists=True, dir_okay=False)


def _get_client(*, require_session=False):
    """Create a client for the selected service and session."""
    ctx = click.get_current_context()
    session_id = ctx.parent.params["session_id"] if require_session else None
    if require_session and not (session_id and session_id.strip()):
        raise click.UsageError(
            "Supply --session-id before the task, using the ID from service learn or service restore."
        )

    from ..client import TimeSeriesAI

    try:
        client = TimeSeriesAI()
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, OSError):
            raise classified(click.ClickException(str(error)), "ENVIRONMENT") from error
        raise click.ClickException(str(error)) from error
    client.chat_session_id = session_id
    ctx.call_on_close(client.http_session.close)
    log = None

    def record_progress(message):
        nonlocal log
        if log is None:
            path = Path(mkdtemp(prefix="ai4ts-service-")) / "service.log"
            log = ctx.with_resource(path.open("x", encoding="utf-8", buffering=1))
            click.echo(f"Service log: {path}", err=True)
        log.write(message + "\n")

    client._response_progress = record_progress
    return client


def _call(method, **kwargs):
    from requests import HTTPError

    try:
        with cli_diagnostics():
            return method(**kwargs)
    except HTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        if status == 401:
            remedy = "Update the key with ai4ts-cli config set-key or TIMESERIESAI_API_KEY."
        elif status == 415:
            remedy = "Check that the uploaded FILE is a readable CSV with ai4ts-cli data validate FILE."
        else:
            remedy = (
                "Inspect the configured endpoint with ai4ts-cli config show and the service's session or outage status."
            )
        raise click.ClickException(f"Service returned HTTP {status}. {remedy}") from error
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(shown(error)) from error


def _display_result(result, label):
    """Display a task result in a readable format."""
    import numpy as np

    click.echo(click.style(f"{label}:", fg="cyan", bold=True))
    if isinstance(result, np.ndarray):
        click.echo(f"  Shape: {result.shape}")
        click.echo(f"  Dtype: {result.dtype}")
        preview = np.array2string(result, threshold=30, edgeitems=2)
        click.echo(f"  Data preview: {' '.join(preview.split())}")
    elif isinstance(result, dict):
        for key in list(result)[:10]:
            click.echo(f"  {key}: {short_repr(result[key])}")
        if len(result) > 10:
            click.echo(f"  … ({len(result) - 10} more fields)")
    else:
        click.echo(f"  {short_repr(result)}")


def _run_task(operation, label, file, **kwargs):
    client = _get_client(require_session=True)
    result = _call(getattr(client, operation), data=file, **kwargs)
    if result is None:
        raise click.ClickException(
            f"The service returned no {label.lower()} result. Inspect the supplied --session-id and the service status."
        )
    if not publish({"operation": operation, "preview": short_repr(result)}):
        _display_result(result, label)


@service.command()
@click.argument("file", type=_CSV_FILE)
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), help="Directory for the full training log.")
def learn(file, output):
    """Upload training CSV data and print the new session ID."""
    client = _get_client()
    try:
        root = output or Path(mkdtemp(prefix="ai4ts-training-"))
        root.mkdir(parents=True, exist_ok=True)
        log = root / "training.log"
        with log.open("x", encoding="utf-8", buffering=1) as stream:
            client._response_progress = lambda message: stream.write(message + "\n")
            click.echo(f"Training log: {log}", err=True)
            result = _call(client.learn, data=file)
    except OSError as error:
        raise click.ClickException(
            f"Could not write the training log. Choose a writable --output without training.log. {error}"
        ) from error
    if publish({"session_id": client.chat_session_id, "training_log": str(log)}):
        return
    if result is not None:
        _display_result(result, "Learning result")
    click.echo(f"Session ID: {client.chat_session_id}")


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
def impute(file):
    """Impute missing values in a CSV or in the session data."""
    _run_task("impute", "Imputed data", file)


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
@click.option("--steps", "-n", type=int, help="Number of future steps to forecast.")
def forecast(file, steps):
    """Forecast future values from a CSV or the session data."""
    _run_task("forecast", "Forecast", file, n_forecast_steps=steps)


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
def classify(file):
    """Classify time-series samples from a CSV or the session data."""
    _run_task("classify", "Classification", file)


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
@click.option("--anomaly-rate", "-r", type=float, default=0.01, help="Expected anomaly rate (0.0-1.0).")
def detect(file, anomaly_rate):
    """Detect anomalies in a CSV or the session data."""
    _run_task("detect", "Detection", file, anomaly_rate=anomaly_rate)


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
@click.option("--n-clusters", "-k", type=int, help="Number of clusters to form.")
def cluster(file, n_clusters):
    """Cluster time series from a CSV or the session data."""
    _run_task("cluster", "Clustering", file, n_clusters=n_clusters)


@service.command()
@click.argument("file", type=_CSV_FILE, required=False)
@click.option("--anomaly-rate", "-r", type=float, default=0.0, help="Expected anomaly rate (0.0-1.0).")
def clean(file, anomaly_rate):
    """Clean and denoise a CSV or the session data."""
    _run_task("clean", "Cleaned data", file, anomaly_rate=anomaly_rate)


@service.command()
@click.option("--alias", "-a", help="Friendly alias for the saved session.")
def persist(alias):
    """Persist a service session for later restoration."""
    client = _get_client(require_session=True)
    _call(client.persist, alias=alias)
    if not publish({"session_id": client.chat_session_id, "persisted": True}):
        click.echo(f"Session persisted: {client.chat_session_id}")


@service.command()
@click.argument("session_id")
def restore(session_id):
    """Restore a persisted service session and print its session ID."""
    client = _get_client()
    _call(client.restore, session_id=session_id)
    if not publish({"session_id": client.chat_session_id}):
        click.echo(f"Session ID: {client.chat_session_id}")
