"""Unit tests for shadow-trial comparison, rollout ledger, and automatic promotion gate."""

from __future__ import annotations

import os
import tempfile
import unittest

from gasket_fit_rank.rule_rollout_gate import (
    InspectionRuleSpec,
    InspectionSample,
    PromotionGateConfig,
    RuleRolloutLedger,
    RuleRolloutService,
    RuleTrialService,
    RuleVersionConflictError,
    RuleVersionStateError,
    compute_ranking_digest,
)

RULE_V1 = InspectionRuleSpec("inspection-rule", 50.0, 80.0, 15.0, "baseline")
RULE_V2 = InspectionRuleSpec("inspection-rule", 55.0, 75.0, 25.0, "tightened uv+hardness")
# Looser candidate: would release strips the baseline rejects (non-durable release risk).
RULE_V3_LOOSE = InspectionRuleSpec("inspection-rule", 45.0, 85.0, 8.0, "loosened")


def _batch(batch_id: str, seed: int, n: int = 20) -> list[InspectionSample]:
    import random

    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(
            InspectionSample(
                sample_id=f"{batch_id}-S{i:03d}",
                batch_id=batch_id,
                shore_hardness=round(rng.uniform(48, 82), 4),
                uv_aging_margin=round(rng.uniform(5, 70), 4),
                compression_set_pct=round(rng.uniform(10, 40), 4),
                fit_relevance=round(rng.random(), 4),
                shard_id=f"shard-{i % 3}",
            )
        )
    return out


class TestRuleTrialComparison(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RuleTrialService()

    def test_same_payload_digest_and_diff_verdict(self) -> None:
        samples = _batch("B1", seed=11)
        base, cand, cmp_res = self.svc.run_trial(samples, RULE_V1, RULE_V2, "B1")
        self.assertEqual(base.total_samples, cand.total_samples)
        self.assertTrue(cmp_res.payload_digest)
        # Tightened rule can only reject more, never release more.
        self.assertGreaterEqual(base.qualified_count, cand.qualified_count)
        self.assertEqual(cmp_res.newly_qualified, ())
        self.assertTrue(set(cmp_res.newly_rejected).issubset(set(cmp_res.candidate_rejected)))
        self.assertFalse(cmp_res.ranking_digest_equal)

    def test_loose_rule_releases_baseline_rejected(self) -> None:
        samples = _batch("B1", seed=11)
        base, cand, cmp_res = self.svc.run_trial(samples, RULE_V1, RULE_V3_LOOSE, "B1")
        self.assertGreater(len(cmp_res.newly_qualified), 0)
        self.assertEqual(cmp_res.newly_rejected, ())


class TestRuleRolloutLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = RuleRolloutLedger(":memory:")
        self.v1 = self.ledger.register_candidate(RULE_V1, activate=True)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_revisions_are_immutable_and_ordered(self) -> None:
        v2 = self.ledger.register_candidate(RULE_V2)
        self.assertEqual(v2.revision, self.v1.revision + 1)
        self.assertEqual(v2.status, "candidate")
        active = self.ledger.get_active_rule()
        self.assertEqual(active.rule_id, RULE_V1.rule_id)
        self.assertEqual(active.revision, self.v1.revision)

    def test_failed_activation_keeps_old_rule(self) -> None:
        v2 = self.ledger.register_candidate(RULE_V2)
        with self.assertRaises(RuleVersionConflictError):
            self.ledger.activate_candidate(RULE_V2.rule_id, v2.revision, expected_active_revision=999)
        active = self.ledger.get_active_rule()
        self.assertEqual(active.revision, self.v1.revision)
        with self.assertRaises(RuleVersionStateError):
            self.ledger.activate_candidate(RULE_V2.rule_id, 9999)
        self.assertEqual(self.ledger.get_active_rule().revision, self.v1.revision)

    def test_successful_activation_supersedes_and_blocks_replay(self) -> None:
        v2 = self.ledger.register_candidate(RULE_V2)
        result = self.ledger.activate_candidate(RULE_V2.rule_id, v2.revision)
        self.assertEqual(result.superseded_rule_id, None)  # same rule_id, new revision
        self.assertEqual(self.ledger.get_active_rule().revision, v2.revision)
        # The prior revision of the same rule_id is superseded, so its replay is refused.
        self.assertEqual(self.ledger.get_rule_revision(RULE_V1.rule_id, self.v1.revision).status, "superseded")
        with self.assertRaises(RuleVersionStateError):
            self.ledger.assert_candidate_current(RULE_V1.rule_id, self.v1.revision)
        with self.assertRaises(RuleVersionStateError):
            self.ledger.activate_candidate(RULE_V2.rule_id, v2.revision)  # already active
        # A genuinely different rule line is marked superseded when activated afterwards.
        other = InspectionRuleSpec("other-rule", 50.0, 80.0, 15.0)
        other_rec = self.ledger.register_candidate(other, activate=True)
        self.assertEqual(self.ledger.get_active_rule().rule_id, "other-rule")
        self.assertEqual(other_rec.status, "active")
        with self.assertRaises((RuleVersionConflictError, RuleVersionStateError)):
            self.ledger.assert_candidate_current(RULE_V2.rule_id, v2.revision)

    def test_rejected_candidate_cannot_activate(self) -> None:
        v2 = self.ledger.register_candidate(RULE_V2)
        rejected = self.ledger.reject_candidate(RULE_V2.rule_id, v2.revision)
        self.assertEqual(rejected.status, "rejected")
        with self.assertRaises(RuleVersionStateError):
            self.ledger.activate_candidate(RULE_V2.rule_id, v2.revision)

    def test_trial_rows_are_idempotent_and_digest_bound(self) -> None:
        samples = _batch("B1", seed=3)
        ranking = RuleTrialService()
        base, cand, _ = ranking.run_trial(samples, RULE_V1, RULE_V2, "B1")
        digest = "digest-a"
        r1 = self.ledger.record_trial(
            "t1", "B1", self.v1, digest, base.total_samples, base.qualified_count,
            base.rejected_count, compute_ranking_digest(base.ranking),
        )
        r2 = self.ledger.record_trial(
            "t1", "B1", self.v1, digest, base.total_samples, base.qualified_count,
            base.rejected_count, compute_ranking_digest(base.ranking),
        )
        self.assertEqual(r1.trial_id, r2.trial_id)
        with self.assertRaises(RuleVersionConflictError):
            self.ledger.record_trial(
                "t1", "B1", self.v1, "digest-tampered", base.total_samples,
                base.qualified_count, base.rejected_count, "x",
            )

    def test_file_backed_rollout_ledger_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rule_rollout.db")
            w1 = RuleRolloutLedger(path)
            w1.register_candidate(RULE_V1, activate=True)
            v2 = w1.register_candidate(RULE_V2)
            w1.record_trial("t1", "B1", v2, "d", 10, 6, 4, "abc")
            w1.close()
            w2 = RuleRolloutLedger(path)
            self.assertEqual(w2.get_active_rule().spec.uv_aging_margin_min, 15.0)
            self.assertEqual(len(w2.list_trials()), 1)
            self.assertEqual(w2.count_distinct_trial_batches(RULE_V2.rule_id), 1)
            w2.close()


class TestPromotionGateAndService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RuleRolloutService(
            gate_config=PromotionGateConfig(
                min_trial_batches=3,
                min_total_samples=30,
                max_qualified_ratio_drop=0.35,
                max_newly_rejected_ratio=0.35,
                forbid_newly_qualified=True,
            )
        )
        self.svc.seed_default_rule(RULE_V1)

    def tearDown(self) -> None:
        self.svc.close()

    def test_shadow_trial_does_not_touch_wal_ledger_tables(self) -> None:
        v2 = self.svc.register_candidate(RULE_V2)
        out = self.svc.run_shadow_trial(_batch("B1", 1), v2.revision, RULE_V2)
        self.assertEqual(out["baseline_report"].rule_id, RULE_V1.rule_id)
        self.assertEqual(out["candidate_report"].rule_id, RULE_V2.rule_id)
        # Active rule unchanged; trial evidence lands only in the rollout ledger.
        self.assertEqual(self.svc.get_active_rule().revision, 1)
        all_trials = self.svc.ledger.list_trials()
        cand_trials = self.svc.ledger.list_trials(rule_id=RULE_V2.rule_id, revision=v2.revision)
        self.assertEqual(len(all_trials), 2)
        self.assertEqual(len(cand_trials), 1)
        self.assertEqual(cand_trials[0].payload_digest, out["payload_digest"])

    def test_gate_keeps_baseline_until_enough_evidence(self) -> None:
        v2 = self.svc.register_candidate(RULE_V2)
        self.svc.run_shadow_trial(_batch("B1", 1), v2.revision, RULE_V2)
        res = self.svc.promote_if_passed(RULE_V2.rule_id, v2.revision)
        self.assertIsNone(res["promotion"])
        self.assertEqual(res["decision"].decision, "keep_baseline")
        self.assertTrue(any("insufficient_trial_batches" in r for r in res["decision"].reasons))
        self.assertEqual(self.svc.get_active_rule().revision, 1)

    def test_gate_promotes_tightened_rule_after_sufficient_clean_trials(self) -> None:
        # Controlled dataset: the gentle tightening rejects only a small minority, so all
        # guardrails (batch count, sample volume, procurement drop, no non-durable release) pass.
        gentle = InspectionRuleSpec("inspection-rule", 51.0, 79.0, 17.0, "gentle tightening")
        v2 = self.svc.register_candidate(gentle)
        comparisons = []
        for k in range(3):
            samples = []
            for i in range(12):
                # 10 of 12 stay well inside both rule bands; 2 sit in the rejected margin.
                shore = 60.0 if i < 10 else (49.0 if i == 10 else 81.0)
                uv = 40.0 if i < 10 else (10.0 if i == 11 else 40.0)
                samples.append(
                    InspectionSample(
                        sample_id=f"B{k}-S{i:03d}", batch_id=f"B{k}",
                        shore_hardness=shore, uv_aging_margin=uv,
                        fit_relevance=0.5 + i * 0.01, shard_id=f"shard-{i % 3}",
                    )
                )
            out = self.svc.run_shadow_trial(samples, v2.revision, gentle)
            comparisons.append(out["comparison"])
        decision = self.svc.evaluate_promotion(gentle.rule_id, v2.revision, comparisons)
        self.assertTrue(decision.satisfied, decision.reasons)
        res = self.svc.promote_if_passed(gentle.rule_id, v2.revision, comparisons)
        self.assertIsNotNone(res["promotion"])
        self.assertEqual(self.svc.get_active_rule().revision, v2.revision)
        # Old revision replay is rejected after the switch.
        with self.assertRaises((RuleVersionConflictError, RuleVersionStateError)):
            self.svc.ledger.assert_candidate_current(RULE_V1.rule_id, 1)
        # Replaying the same promotion request is refused because it is no longer a candidate.
        with self.assertRaises(RuleVersionStateError):
            self.svc.ledger.activate_candidate(gentle.rule_id, v2.revision)

    def test_gate_blocks_loose_rule_that_releases_non_durable_strips(self) -> None:
        v3 = self.svc.register_candidate(RULE_V3_LOOSE)
        comparisons = []
        for k in range(3):
            out = self.svc.run_shadow_trial(_batch(f"B{k}", seed=200 + k, n=20), v3.revision, RULE_V3_LOOSE)
            comparisons.append(out["comparison"])
        res = self.svc.promote_if_passed(RULE_V3_LOOSE.rule_id, v3.revision, comparisons)
        self.assertIsNone(res["promotion"])
        self.assertTrue(
        any("candidate_releases_baseline_rejected_strips" in r for r in res["decision"].reasons)
        )
        self.assertEqual(self.svc.get_active_rule().spec.rule_id, RULE_V1.rule_id)

    def test_gate_blocks_when_drop_exceeds_procurement_tolerance(self) -> None:
        brutal = InspectionRuleSpec("inspection-rule", 75.0, 76.0, 65.0, "near total block")
        v2 = self.svc.register_candidate(brutal)
        comparisons = []
        for k in range(3):
            out = self.svc.run_shadow_trial(_batch(f"B{k}", seed=300 + k, n=20), v2.revision, brutal)
            comparisons.append(out["comparison"])
        res = self.svc.promote_if_passed(brutal.rule_id, v2.revision, comparisons)
        self.assertIsNone(res["promotion"])
        reasons = " ".join(res["decision"].reasons)
        self.assertTrue("procurement_tolerance" in reasons or "newly_rejected_ratio" in reasons)


if __name__ == "__main__":
    unittest.main()
