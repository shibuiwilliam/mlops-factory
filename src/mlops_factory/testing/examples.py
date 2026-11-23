"""Valid example documents for tests (C01/H03). Each builder returns plain dicts
so tests can mutate one field and expect a specific rejection."""

from __future__ import annotations

from typing import Any

D = "sha256:" + "a" * 64
D2 = "sha256:" + "b" * 64
D3 = "sha256:" + "c" * 64
T0 = "2026-11-14T00:00:00Z"
T1 = "2026-11-14T01:00:00Z"
OWNER = {"role": "model_operator", "name": "local-operator"}
METRIC = {
    "name": "average_precision",
    "direction": "maximize",
    "unit": "ratio",
    "definition": "sklearn.metrics.average_precision_score",
}


def business() -> dict[str, Any]:
    return {
        "schema_version": "factory.contract.business/v1",
        "case": "anomaly",
        "owner": {"role": "business_owner", "name": "local-operator"},
        "decision": "which machine readings to send to maintenance review",
        "objective": "find failures early under an alert-rate cap",
        "target_population": "AI4I synthetic machine readings",
        "current_method": "none (no automated screening)",
        "primary_metric": METRIC,
        "loss_assumptions": [
            {
                "name": "missed_failure_cost",
                "value": {
                    "unknown": True,
                    "owner": "business_owner",
                    "resolution_task": "G01",
                    "blocks": ["approve_release"],
                    "note": "loss ratio not agreed",
                },
                "unit": "relative",
                "assumption": "to be agreed by business owner",
            }
        ],
        "non_applicable_uses": ["real equipment control"],
        "prohibited_uses": ["automatic machine shutdown"],
    }


def data() -> dict[str, Any]:
    return {
        "schema_version": "factory.contract.data/v1",
        "case": "anomaly",
        "owner": OWNER,
        "assets": ["ai4i2020"],
        "rights": {
            "license": "CC BY 4.0",
            "source_url": "https://archive.ics.uci.edu/dataset/601",
            "redistribution": "attribution required",
            "personal_data": "none",
        },
        "row_id": "UDI",
        "columns": [
            {"name": "UDI", "dtype": "int", "role": "id"},
            {"name": "Torque [Nm]", "dtype": "float", "role": "feature", "unit": "Nm"},
            {"name": "TWF", "dtype": "int", "role": "forbidden", "reason": "failure mode"},
            {"name": "Machine failure", "dtype": "int", "role": "target"},
        ],
        "label": {
            "column": "Machine failure",
            "positive_value": 1,
            "source": "original",
            "delay": "replayed with a fixed delay",
        },
        "time": {
            "available_at_rule": "no time axis; rows are independent",
            "source_timezone": "unprovided",
            "assumption": "no real timestamps exist",
        },
        "split": {
            "method": "stratified_random",
            "fractions": {"train": 0.6, "dev": 0.2, "acceptance": 0.2},
            "seed": 20261114,
        },
    }


def experiment() -> dict[str, Any]:
    budget = {
        "max_trials_per_request": 3,
        "max_trial_minutes": 10,
        "max_request_minutes": 30,
        "max_cpu_hours": 1,
        "max_llm_usd_estimated": 2,
    }
    return {
        "schema_version": "factory.contract.experiment/v1",
        "case": "anomaly",
        "owner": OWNER,
        "models": [
            {"id": "robust-distance", "family": "robust_distance", "role": "baseline", "loader": "npz"},
            {"id": "iforest", "family": "isolation_forest", "role": "comparison", "loader": "skops"},
        ],
        "allowed_changes": ["feature transforms within allowed columns"],
        "allowed_operations": ["inspect", "submit_trial", "freeze"],
        "budgets": {"lite": budget},
        "seeds": [0],
    }


def evaluation() -> dict[str, Any]:
    pending = {
        "unknown": True,
        "owner": "evaluation_owner",
        "resolution_task": "G01",
        "blocks": ["evaluate", "approve_release"],
        "note": "fixed from dev baseline in G01",
    }
    return {
        "schema_version": "factory.contract.evaluation/v1",
        "case": "anomaly",
        "owner": {"role": "evaluation_owner", "name": "local-operator"},
        "version": 1,
        "primary_metric": METRIC,
        "min_improvement": pending,
        "non_inferiority_margin": pending,
        "absolute_floor": pending,
        "min_samples": {"positives": 50, "negatives": 50},
        "ci": {"method": "paired_bootstrap"},
    }


def deployment() -> dict[str, Any]:
    return {
        "schema_version": "factory.contract.deployment/v1",
        "case": "anomaly",
        "owner": OWNER,
        "slo": {
            "p95_latency_ms": 300,
            "max_error_rate": 0.01,
            "rollback_seconds": 30,
            "load_rps": 5,
            "load_seconds": 120,
        },
        "compatibility_checks": ["input schema digest equal"],
        "batch_max_failed_row_rate": 0.0,
        "fallback": "keep previous release",
    }


def autonomy() -> dict[str, Any]:
    return {
        "schema_version": "factory.contract.autonomy/v1",
        "case": "anomaly",
        "owner": {"role": "factory_admin", "name": "local-operator"},
        "standing_grants": [
            {
                "id": "agent-dev",
                "actor_role": "agent",
                "operations": ["inspect", "submit_trial", "freeze"],
                "granted_by": "factory_admin",
                "granted_at": T0,
            }
        ],
        "human_decisions": [
            {
                "item": "loss-ratio",
                "description": "agree loss ratio",
                "owner_role": "business_owner",
                "status": "pending",
            }
        ],
        "stop_conditions": ["budget exhausted"],
    }


def data_manifest() -> dict[str, Any]:
    return {
        "schema_version": "factory.manifest.data/v1",
        "asset_id": "ai4i2020",
        "kind": "raw",
        "case": "anomaly",
        "source": {
            "url": "https://archive.ics.uci.edu/x.zip",
            "license": "CC BY 4.0",
            "publisher": "UCI",
            "retrieved_at": T0,
        },
        "files": [{"path": "ai4i2020.csv", "digest": D, "bytes": 10}],
        "created_at": T0,
    }


def candidate() -> dict[str, Any]:
    return {
        "schema_version": "factory.candidate/v1",
        "case": "anomaly",
        "model_id": "iforest",
        "source_snapshot": D,
        "git_head": None,
        "uv_lock": D,
        "dvc_lock": None,
        "contracts": {"business": D, "data": D, "experiment": D},
        "data_manifest": D,
        "split_manifest": D2,
        "transforms": [],
        "artifacts": [{"path": "model.skops", "digest": D3, "loader": "skops"}],
        "input_schema": D,
        "output_schema": D,
        "run": {"job_id": "job-1", "trial_key": "trial-1", "mlflow_run_id": "abc"},
        "environment": {"python": "3.12.9", "platform": "macOS-27", "machine": "arm64", "device": "cpu"},
        "inference_config": {"threshold": 0.5},
        "seed": 0,
        "created_at": T0,
    }


def evaluation_report(candidate_digest: str = D) -> dict[str, Any]:
    return {
        "schema_version": "factory.evaluation/v1",
        "candidate": candidate_digest,
        "evaluation_contract": D,
        "evaluator": D,
        "data_manifest": D,
        "predictions": D2,
        "baseline_candidate": None,
        "metrics": [{"name": "average_precision", "value": 0.4, "ci_low": 0.3, "ci_high": 0.5, "n": 2000}],
        "verdict": "inconclusive",
        "reasons": ["thresholds pending G01"],
        "isolation": "native_logical",
        "created_at": T1,
    }


def permit(candidate_digest: str = D, report_digest: str = D2) -> dict[str, Any]:
    return {
        "schema_version": "factory.permit/v1",
        "permit_id": "permit-1",
        "candidate": candidate_digest,
        "evaluation_report": report_digest,
        "target": {"case": "anomaly"},
        "expected_current_release": None,
        "approved_by": {"actor_id": "operator", "role": "model_operator"},
        "issued_at": T0,
        "expires_at": T1,
    }


def run_record() -> dict[str, Any]:
    return {
        "schema_version": "factory.run/v1",
        "trial_key": "trial-1",
        "job_id": "job-1",
        "attempt": 1,
        "state": "succeeded",
        "device": "cpu",
        "started_at": T0,
        "ended_at": T1,
        "resources": {"wall_seconds": 3600},
    }


def feedback() -> dict[str, Any]:
    return {
        "schema_version": "factory.feedback/v1",
        "feedback_id": "fb-1",
        "prediction_id": "pred-1",
        "label": 1,
        "source": "original",
        "observed_at": T0,
        "recorded_at": T1,
        "version": 1,
        "maturity": "mature",
    }


VALID_BUILDERS = {
    "business": business,
    "data": data,
    "experiment": experiment,
    "evaluation": evaluation,
    "deployment": deployment,
    "autonomy": autonomy,
    "data_manifest": data_manifest,
    "candidate": candidate,
    "evaluation_report": evaluation_report,
    "permit": permit,
    "run_record": run_record,
    "feedback": feedback,
}
