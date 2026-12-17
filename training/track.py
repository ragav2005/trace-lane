"""MLflow tracking in a local store (runs/mlflow.db). One run per output folder: a resumed training continues it."""
from __future__ import annotations

import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def revision() -> str:
    """Code version: the REVISION file the sync hook writes on the VMs, else git."""
    p = os.path.join(ROOT, "REVISION")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return fh.read().strip()
    r = subprocess.run(["git", "-C", ROOT, "describe", "--always", "--dirty"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def start(experiment: str, out: str, params: dict, uri: str | None = None):
    """Start (or continue) the MLflow run belonging to ``out`` and return the mlflow module."""
    import mlflow
    if uri is None:
        os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
        uri = "sqlite:///" + os.path.join(ROOT, "runs", "mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    idf = os.path.join(out, "mlflow_run_id")
    if os.path.exists(idf):
        with open(idf, encoding="utf-8") as fh:
            mlflow.start_run(run_id=fh.read().strip())
    else:
        run = mlflow.start_run(run_name=os.path.basename(os.path.normpath(out)))
        mlflow.log_params(params)
        with open(idf, "w", encoding="utf-8") as fh:
            fh.write(run.info.run_id)
    mlflow.set_tag("revision", revision())
    return mlflow
