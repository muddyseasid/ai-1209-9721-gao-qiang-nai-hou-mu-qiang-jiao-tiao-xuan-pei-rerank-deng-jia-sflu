"""Standard-library ThreadingHTTPServer API and direct route dispatcher."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import urlparse

from gasket_fit_rank.gasket_ckpt_wal import (
    GasketCkptWalService,
    PolicyConflictError,
    StalePolicyError,
)
from gasket_fit_rank.rule_rollout_gate import (
    InspectionRuleSpec,
    InspectionSample,
    RuleRolloutLedger,
    RuleRolloutService,
    RuleValidationError,
    RuleVersionConflictError,
    RuleVersionStateError,
)
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService

ROUTES = (
    {"method": "GET", "path": "/healthz", "description": "Service and WAL ledger health probe"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/gasket/state", "description": "Active policy version, weights, and freeze stats"},
    {"method": "POST", "path": "/api/v1/gasket/batches", "description": "Submit gasket profile batch for ranking update"},
    {"method": "POST", "path": "/api/v1/gasket/policies/rollback", "description": "Roll back active policy version and freeze stale checkpoints"},
    {"method": "GET", "path": "/api/v1/gasket/audit", "description": "Fetch reconciliation summary and audit journal entries"},
    {"method": "GET", "path": "/api/v1/inspection-rules/active", "description": "Active inspection rule thresholds and revision"},
    {"method": "POST", "path": "/api/v1/inspection-rules/candidates", "description": "Register a candidate inspection rule revision without activating it"},
    {"method": "POST", "path": "/api/v1/inspection-rules/trials", "description": "Shadow-run baseline and candidate rule on the same inspection batch"},
    {"method": "GET", "path": "/api/v1/inspection-rules/trials", "description": "List persisted shadow-trial rows (never written to the formal ledger)"},
    {"method": "POST", "path": "/api/v1/inspection-rules/promotions/evaluate", "description": "Evaluate the automatic promotion gate for a candidate rule"},
    {"method": "POST", "path": "/api/v1/inspection-rules/promotions/activate", "description": "Atomically activate a candidate that passed the gate; old rule survives failure"},
)


def _rule_record_to_dict(record) -> dict[str, Any]:
    return {
        "rule_id": record.rule_id,
        "revision": record.revision,
        "status": record.status,
        "created_at_ms": record.created_at_ms,
        "promoted_at_ms": record.promoted_at_ms,
        "spec": record.spec.to_dict(),
    }


def _parse_rule_spec(body: dict[str, Any]) -> InspectionRuleSpec:
    return InspectionRuleSpec(
        rule_id=str(body.get("rule_id", "")).strip(),
        shore_hardness_min=float(body["shore_hardness_min"]),
        shore_hardness_max=float(body["shore_hardness_max"]),
        uv_aging_margin_min=float(body["uv_aging_margin_min"]),
        description=str(body.get("description", "")),
    )


def _parse_inspection_samples(body: dict[str, Any]) -> list[InspectionSample]:
    raw_items = body.get("samples")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("samples must be a non-empty list")
    batch_id = str(body.get("batch_id", "")).strip()
    samples: list[InspectionSample] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"sample at index {idx} must be an object")
        sample_id = str(item.get("sample_id", "")).strip()
        if not sample_id:
            raise ValueError(f"sample at index {idx} requires sample_id")
        samples.append(
            InspectionSample(
                sample_id=sample_id,
                batch_id=str(item.get("batch_id", batch_id)).strip() or batch_id,
                shore_hardness=float(item.get("shore_hardness", 0.0)),
                uv_aging_margin=float(item.get("uv_aging_margin", 0.0)),
                compression_set_pct=float(item.get("compression_set_pct", 0.0)),
                wind_load_kpa=float(item.get("wind_load_kpa", 0.0)),
                fit_relevance=float(item.get("fit_relevance", 0.0)),
                shard_id=str(item.get("shard_id", "shard-0")).strip() or "shard-0",
                event_ts_ms=int(item.get("event_ts_ms", 0)),
            )
        )
    return samples


def dispatch_request(
    method: str,
    raw_path: str,
    payload: dict[str, Any] | None,
    service: SealReconcileLogService,
    rule_service: RuleRolloutService | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure in-process request dispatcher for HTTP endpoints."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    verb = method.upper()
    rules = rule_service or _DEFAULT_RULE_SERVICE

    try:
        if verb == "GET" and path == "/healthz":
            state = service.get_state_snapshot()
            return 200, {
                "status": "ok",
                "active_version": state["active_version"],
                "revision": state["revision"],
            }

        if verb == "GET" and path == "/routes":
            return 200, {"routes": list(ROUTES)}

        if verb == "GET" and path == "/api/v1/gasket/state":
            return 200, service.get_state_snapshot()

        if verb == "GET" and path == "/api/v1/gasket/audit":
            summary = service.get_audit_summary(limit=50)
            return 200, {
                "active_version": summary.active_version,
                "active_revision": summary.active_revision,
                "active_weights": list(summary.active_weights),
                "total_checkpoints": summary.total_checkpoints,
                "frozen_checkpoints": summary.frozen_checkpoints,
                "entries": list(summary.entries),
            }

        if verb == "POST" and path == "/api/v1/gasket/batches":
            body = payload or {}
            if "policy_version" not in body or not body["policy_version"]:
                body = dict(body)
                body["policy_version"] = service.ledger.get_active_policy().version_id
            batch = service.ingestor.parse_raw_batch(body)
            queries_per_slice = int(body.get("queries_per_slice", 4))
            pad_per_query = int(body.get("pad_candidates_per_query", 0))
            step_index = int(body.get("step_index", 0))
            expected_rev = body.get("expected_revision")
            if expected_rev is not None:
                expected_rev = int(expected_rev)
            report = service.process_batch(
                batch,
                queries_per_slice=queries_per_slice,
                pad_candidates_per_query=pad_per_query,
                expected_revision=expected_rev,
                step_index=step_index,
            )
            return 200, report.to_dict()

        if verb == "POST" and path == "/api/v1/gasket/policies/rollback":
            body = payload or {}
            target_version = str(body.get("target_version", "")).strip()
            if not target_version:
                return 400, {"error": "bad_request", "detail": "target_version is required"}
            expected_rev = body.get("expected_revision")
            if expected_rev is not None:
                expected_rev = int(expected_rev)
            rb = service.rollback_policy(target_version, expected_revision=expected_rev)
            return 200, {
                "status": "rolled_back",
                "target_version": rb.target_version,
                "new_revision": rb.new_revision,
                "restored_weights": list(rb.restored_weights),
                "frozen_batches": rb.frozen_batches,
                "frozen_checkpoints": rb.frozen_checkpoints,
            }

        if verb == "GET" and path == "/api/v1/inspection-rules/active":
            record = rules.get_active_rule()
            return 200, _rule_record_to_dict(record)

        if verb == "POST" and path == "/api/v1/inspection-rules/candidates":
            body = payload or {}
            spec = _parse_rule_spec(body)
            record = rules.register_candidate(spec)
            return 201, _rule_record_to_dict(record)

        if verb == "POST" and path == "/api/v1/inspection-rules/trials":
            body = payload or {}
            samples = _parse_inspection_samples(body)
            candidate_revision = int(body["candidate_revision"])
            candidate_spec = _parse_rule_spec(body)
            top_k = body.get("top_k")
            result = rules.run_shadow_trial(
                samples,
                candidate_revision=candidate_revision,
                candidate_spec=candidate_spec,
                batch_id=str(body.get("batch_id", "")).strip() or None,
                top_k=int(top_k) if top_k is not None else None,
            )
            return 200, {
                "payload_digest": result["payload_digest"],
                "baseline_report": result["baseline_report"].to_dict(),
                "candidate_report": result["candidate_report"].to_dict(),
                "comparison": result["comparison"].to_dict(),
                "ledger_isolation": "shadow_trial_rows_only",
            }

        if verb == "GET" and path == "/api/v1/inspection-rules/trials":
            query = urlparse(raw_path).query
            params = dict(pair.split("=", 1) for pair in query.split("&") if "=" in pair)
            rule_id = params.get("rule_id")
            batch_id = params.get("batch_id")
            rows = rules.ledger.list_trials(rule_id=rule_id, batch_id=batch_id)
            return 200, {
                "trials": [
                    {
                        "trial_id": r.trial_id,
                        "batch_id": r.batch_id,
                        "rule_id": r.rule_id,
                        "revision": r.revision,
                        "payload_digest": r.payload_digest,
                        "total_samples": r.total_samples,
                        "qualified_count": r.qualified_count,
                        "rejected_count": r.rejected_count,
                        "ranking_digest": r.ranking_digest,
                        "created_at_ms": r.created_at_ms,
                    }
                    for r in rows
                ]
            }

        if verb == "POST" and path == "/api/v1/inspection-rules/promotions/evaluate":
            body = payload or {}
            decision = rules.evaluate_promotion(
                candidate_rule_id=str(body["candidate_rule_id"]).strip(),
                candidate_revision=int(body["candidate_revision"]),
            )
            return 200, decision.to_dict()

        if verb == "POST" and path == "/api/v1/inspection-rules/promotions/activate":
            body = payload or {}
            result = rules.promote_if_passed(
                candidate_rule_id=str(body["candidate_rule_id"]).strip(),
                candidate_revision=int(body["candidate_revision"]),
            )
            status_code = 200 if result["promotion"] is not None else 409
            payload_out = {
                "decision": result["decision"].to_dict(),
                "active_rule_id": result["active_rule_id"],
                "promotion": None
                if result["promotion"] is None
                else {
                    "activated_rule_id": result["promotion"].activated_rule_id,
                    "new_revision": result["promotion"].new_revision,
                    "superseded_rule_id": result["promotion"].superseded_rule_id,
                    "status": result["promotion"].status,
                },
            }
            return status_code, payload_out

        return 404, {"error": "not_found", "path": path, "method": verb}

    except RuleVersionConflictError as exc:
        return 409, {"error": "rule_version_conflict", "detail": str(exc)}
    except RuleVersionStateError as exc:
        return 409, {"error": "rule_version_state", "detail": str(exc)}
    except RuleValidationError as exc:
        return 400, {"error": "rule_validation", "detail": str(exc)}
    except PolicyConflictError as exc:
        return 409, {"error": "policy_conflict", "detail": str(exc)}
    except StalePolicyError as exc:
        return 409, {"error": "stale_policy", "detail": str(exc)}
    except (ValueError, TypeError) as exc:
        return 400, {"error": "bad_request", "detail": str(exc)}


class GasketThreadingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding shared ranking and rule-rollout service instances."""

    def __init__(
        self,
        server_address: tuple[str, int],
        service: SealReconcileLogService,
        rule_service: RuleRolloutService,
    ) -> None:
        self.gasket_service = service
        self.rule_service = rule_service
        super().__init__(server_address, GasketRequestHandler)


class GasketRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 JSON request handler for gasket_fit_rank endpoints."""

    server: GasketThreadingServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        status, body = dispatch_request(
            "GET", self.path, None, self.server.gasket_service, self.server.rule_service
        )
        self._send_json(status, body)

    def do_POST(self) -> None:
        try:
            payload = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
            return
        status, body = dispatch_request(
            "POST", self.path, payload, self.server.gasket_service, self.server.rule_service
        )
        self._send_json(status, body)


_DEFAULT_RULE_SPEC = InspectionRuleSpec(
    "inspection-rule-default",
    shore_hardness_min=50.0,
    shore_hardness_max=80.0,
    uv_aging_margin_min=15.0,
    description="seed default EPDM inspection rule",
)
_DEFAULT_RULE_SERVICE = RuleRolloutService()
_DEFAULT_RULE_SERVICE.seed_default_rule(_DEFAULT_RULE_SPEC)


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
    rule_db_path: str | None = None,
) -> GasketThreadingServer:
    """Create a configured ThreadingHTTPServer bound to the given address and WAL DBs."""
    resolved_db = db_path or os.environ.get("GASKET_DB_PATH", ":memory:")
    resolved_rule_db = rule_db_path or os.environ.get("GASKET_RULE_DB_PATH", ":memory:")
    ledger = GasketCkptWalService(resolved_db)
    service = SealReconcileLogService(ledger=ledger)
    rule_ledger = RuleRolloutLedger(resolved_rule_db)
    rule_service = RuleRolloutService(ledger=rule_ledger)
    rule_service.seed_default_rule(_DEFAULT_RULE_SPEC)
    return GasketThreadingServer((host, port), service, rule_service)
