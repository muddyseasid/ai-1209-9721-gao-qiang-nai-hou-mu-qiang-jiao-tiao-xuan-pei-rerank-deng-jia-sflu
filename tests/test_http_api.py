"""Unit tests for HTTP API route dispatch and ephemeral ThreadingHTTPServer smoke check."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService
from gasket_fit_rank.http_api import create_http_server, dispatch_request
from gasket_fit_rank.rule_rollout_gate import (
    InspectionRuleSpec,
    PromotionGateConfig,
    RuleRolloutLedger,
    RuleRolloutService,
)
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService


DEFAULT_RULE = InspectionRuleSpec("inspection-rule", 50.0, 80.0, 15.0, "baseline")
GENTLE_RULE = InspectionRuleSpec("inspection-rule", 51.0, 79.0, 17.0, "gentle")


def _sample_batch_payload(batch_id: str = "HTTP-B1", policy_version: str = "v1.0.0") -> dict:
    return {
        "batch_id": batch_id,
        "policy_version": policy_version,
        "window": {"window_start_ms": 1000, "window_end_ms": 5000, "late_grace_ms": 1000},
        "queries_per_slice": 2,
        "candidates": [
            {
                "query_id": "Q1",
                "profile_id": "EPDM-A",
                "event_ts_ms": 2000,
                "shore_hardness": 64.0,
                "compression_set_pct": 18.0,
                "wind_load_kpa": 3.0,
                "uv_aging_margin": 68.0,
                "fit_relevance": 1.0,
            },
            {
                "query_id": "Q1",
                "profile_id": "EPDM-B",
                "event_ts_ms": 2000,
                "shore_hardness": 74.0,
                "compression_set_pct": 24.0,
                "wind_load_kpa": 4.0,
                "uv_aging_margin": 72.0,
                "fit_relevance": 0.2,
            },
        ],
    }


class TestHttpApi(unittest.TestCase):
    """Tests for direct HTTP route handlers and live socket probe."""

    def setUp(self) -> None:
        self.svc = SealReconcileLogService(GasketCkptWalService(":memory:"))
        self.rule_svc = RuleRolloutService(
            ledger=RuleRolloutLedger(":memory:"),
            gate_config=PromotionGateConfig(min_trial_batches=2, min_total_samples=20),
        )
        self.rule_svc.seed_default_rule(DEFAULT_RULE)

    def tearDown(self) -> None:
        self.svc.close()
        self.rule_svc.close()

    def _dispatch(self, method: str, path: str, payload=None):
        return dispatch_request(method, path, payload, self.svc, self.rule_svc)

    def test_healthz_and_routes_dispatch(self) -> None:
        st_h, body_h = self._dispatch("GET", "/healthz")
        st_r, body_r = self._dispatch("GET", "/routes")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(st_r, 200)
        self.assertEqual(len(body_r["routes"]), 12)

    def test_post_batches_and_get_state_and_audit(self) -> None:
        st, rep = self._dispatch("POST", "/api/v1/gasket/batches", _sample_batch_payload())
        self.assertEqual(st, 200)
        self.assertEqual(rep["status"], "committed")

        st_s, state = self._dispatch("GET", "/api/v1/gasket/state")
        self.assertEqual(st_s, 200)
        self.assertEqual(state["total_checkpoints"], 1)

        st_a, audit = self._dispatch("GET", "/api/v1/gasket/audit")
        self.assertEqual(st_a, 200)
        self.assertGreaterEqual(len(audit["entries"]), 1)

    def test_rollback_endpoint_and_stale_conflict_409(self) -> None:
        self.svc.ledger.register_policy("v2.0.0", (0.5, -0.3, 0.3, 0.2), activate=True)
        self._dispatch("POST", "/api/v1/gasket/batches", _sample_batch_payload("HTTP-V2", "v2.0.0"))

        st_rb, rb = self._dispatch(
            "POST", "/api/v1/gasket/policies/rollback", {"target_version": "v1.0.0"}
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["frozen_checkpoints"], 1)

        st_stale, err = self._dispatch(
            "POST", "/api/v1/gasket/batches", _sample_batch_payload("HTTP-STALE", "v2.0.0")
        )
        self.assertEqual(st_stale, 409)
        self.assertEqual(err["error"], "stale_policy")

    def test_unknown_route_returns_404(self) -> None:
        st, body = self._dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st, 404)
        self.assertEqual(body["error"], "not_found")

    def test_bad_rollback_payload_returns_400(self) -> None:
        st, body = self._dispatch("POST", "/api/v1/gasket/policies/rollback", {})
        self.assertEqual(st, 400)
        self.assertEqual(body["error"], "bad_request")

    def _trial_payload(self, batch_id: str) -> dict:
        samples = []
        for i in range(12):
            shore = 60.0 if i < 10 else (49.0 if i == 10 else 81.0)
            uv = 40.0 if i < 10 else (10.0 if i == 11 else 40.0)
            samples.append(
                {
                    "sample_id": f"{batch_id}-S{i:03d}",
                    "batch_id": batch_id,
                    "shore_hardness": shore,
                    "uv_aging_margin": uv,
                    "fit_relevance": 0.5 + i * 0.01,
                    "shard_id": f"shard-{i % 3}",
                }
            )
        return {
            "batch_id": batch_id,
            "candidate_revision": 2,
            **GENTLE_RULE.to_dict(),
            "samples": samples,
        }

    def test_rule_trial_gate_activate_and_replay_rejection_flow(self) -> None:
        st_active, active_before = self._dispatch("GET", "/api/v1/inspection-rules/active")
        self.assertEqual(st_active, 200)
        self.assertEqual(active_before["revision"], 1)

        st_reg, registered = self._dispatch(
            "POST", "/api/v1/inspection-rules/candidates", GENTLE_RULE.to_dict()
        )
        self.assertEqual(st_reg, 201)
        self.assertEqual(registered["status"], "candidate")

        st_t1, trial1 = self._dispatch(
            "POST", "/api/v1/inspection-rules/trials", self._trial_payload("LAB-B1")
        )
        st_t2, trial2 = self._dispatch(
            "POST", "/api/v1/inspection-rules/trials", self._trial_payload("LAB-B2")
        )
        self.assertEqual(st_t1, 200)
        self.assertEqual(st_t2, 200)
        # Both rule versions provably evaluated the identical payload.
        self.assertEqual(
            trial1["comparison"]["payload_digest"], trial1["payload_digest"]
        )
        self.assertEqual(
            trial1["baseline_report"]["total_samples"],
            trial1["candidate_report"]["total_samples"],
        )

        st_trials, trial_rows = self._dispatch("GET", "/api/v1/inspection-rules/trials?rule_id=inspection-rule")
        self.assertEqual(st_trials, 200)
        self.assertEqual(len(trial_rows["trials"]), 4)

        st_eval, decision = self._dispatch(
            "POST",
            "/api/v1/inspection-rules/promotions/evaluate",
            {"candidate_rule_id": "inspection-rule", "candidate_revision": 2},
        )
        self.assertEqual(st_eval, 200)
        self.assertEqual(decision["decision"], "promote")

        st_act, activated = self._dispatch(
            "POST",
            "/api/v1/inspection-rules/promotions/activate",
            {"candidate_rule_id": "inspection-rule", "candidate_revision": 2},
        )
        self.assertEqual(st_act, 200)
        self.assertEqual(activated["active_rule_id"], "inspection-rule")
        _, active_after = self._dispatch("GET", "/api/v1/inspection-rules/active")
        self.assertEqual(active_after["revision"], 2)
        self.assertEqual(active_after["spec"]["uv_aging_margin_min"], 17.0)

        # Replaying the same activation must be refused (revision no longer a candidate).
        st_replay, replay_err = self._dispatch(
            "POST",
            "/api/v1/inspection-rules/promotions/activate",
            {"candidate_rule_id": "inspection-rule", "candidate_revision": 2},
        )
        self.assertEqual(st_replay, 409)
        self.assertEqual(replay_err["error"], "rule_version_state")

        # Shadow trials remain isolated from the formal WAL training ledger.
        _, state = self._dispatch("GET", "/api/v1/gasket/state")
        self.assertEqual(state["total_checkpoints"], 0)

    def test_rule_gate_keeps_baseline_when_evidence_insufficient(self) -> None:
        self._dispatch("POST", "/api/v1/inspection-rules/candidates", GENTLE_RULE.to_dict())
        self._dispatch("POST", "/api/v1/inspection-rules/trials", self._trial_payload("LAB-ONLY"))
        st, body = self._dispatch(
            "POST",
            "/api/v1/inspection-rules/promotions/activate",
            {"candidate_rule_id": "inspection-rule", "candidate_revision": 2},
        )
        self.assertEqual(st, 409)
        self.assertEqual(body["decision"]["decision"], "keep_baseline")
        self.assertEqual(body["active_rule_id"], "inspection-rule")
        _, active = self._dispatch("GET", "/api/v1/inspection-rules/active")
        self.assertEqual(active["revision"], 1)

    def test_invalid_rule_spec_returns_400(self) -> None:
        bad = GENTLE_RULE.to_dict()
        bad["shore_hardness_min"] = 90.0
        st, body = self._dispatch("POST", "/api/v1/inspection-rules/candidates", bad)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"], "rule_validation")

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/v1/inspection-rules/active", timeout=2
            ) as resp:
                self.assertEqual(resp.status, 200)
                rule_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("spec", rule_data)
        finally:
            server.shutdown()
            server.gasket_service.close()
            server.rule_service.close()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
