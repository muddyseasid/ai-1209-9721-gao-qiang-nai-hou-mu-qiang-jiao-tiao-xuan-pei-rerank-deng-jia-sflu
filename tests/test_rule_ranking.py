"""Unit tests for deterministic inspection-rule ranking and shard-stream parity."""

from __future__ import annotations

import random
import unittest

from gasket_fit_rank.rule_rollout_gate import (
    InspectionRuleSpec,
    InspectionSample,
    RuleRankingService,
    RuleValidationError,
    compute_ranking_digest,
)


def _sample(sample_id: str, shard: str = "shard-0", shore: float = 65.0, uv: float = 30.0, rel: float = 0.5) -> InspectionSample:
    return InspectionSample(
        sample_id=sample_id,
        batch_id="B1",
        shore_hardness=shore,
        uv_aging_margin=uv,
        fit_relevance=rel,
        shard_id=shard,
    )


RULE_V1 = InspectionRuleSpec("rule-v1", 50.0, 80.0, 15.0, "baseline")
RULE_V2_TIGHT = InspectionRuleSpec("rule-v2", 55.0, 75.0, 25.0, "tightened")


class TestRuleRanking(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RuleRankingService()

    def test_invalid_rule_thresholds_rejected(self) -> None:
        with self.assertRaises(RuleValidationError):
            InspectionRuleSpec("bad", 90.0, 50.0, 10.0)
        with self.assertRaises(RuleValidationError):
            InspectionRuleSpec("bad", -1.0, 50.0, 10.0)
        with self.assertRaises(RuleValidationError):
            InspectionRuleSpec("", 50.0, 80.0, 10.0)

    def test_qualification_verdict_and_reject_reasons(self) -> None:
        soft_bad = _sample("S-soft", shore=40.0, uv=40.0)
        uv_bad = _sample("S-uv", shore=60.0, uv=5.0)
        good = _sample("S-good", shore=60.0, uv=40.0)
        both_bad = _sample("S-both", shore=90.0, uv=5.0)
        report = self.svc.rank_batch([soft_bad, uv_bad, good, both_bad], RULE_V1)
        by_id = {r.sample_id: r for r in report.ranking}
        self.assertTrue(by_id["S-good"].qualified)
        self.assertEqual(by_id["S-soft"].reject_reasons, ("shore_hardness_below_min",))
        self.assertEqual(by_id["S-uv"].reject_reasons, ("uv_aging_margin_below_min",))
        self.assertEqual(
            by_id["S-both"].reject_reasons,
            ("shore_hardness_above_max", "uv_aging_margin_below_min"),
        )
        self.assertEqual(report.qualified_count, 1)
        self.assertEqual(report.rejected_count, 3)

    def test_qualified_first_then_explicit_tie_breakers(self) -> None:
        samples = [
            _sample("A", rel=0.2, uv=30.0, shore=70.0),
            _sample("B", rel=0.9, uv=20.0, shore=60.0),
            _sample("C", rel=0.9, uv=40.0, shore=60.0),
            _sample("D", rel=0.9, uv=40.0, shore=58.0),
            _sample("E", rel=0.9, uv=40.0, shore=58.0),
            _sample("F", rel=0.95, uv=10.0, shore=60.0),  # rejected
        ]
        report = self.svc.rank_batch(samples, RULE_V1)
        order = [r.sample_id for r in report.ranking]
        # Qualified before rejected; within qualified: relevance desc, uv desc, shore asc, id asc.
        self.assertEqual(order, ["D", "E", "C", "B", "A", "F"])
        self.assertEqual([r.rank for r in report.ranking], [1, 2, 3, 4, 5, 6])

    def test_arrival_order_does_not_change_ranking(self) -> None:
        rng = random.Random(2026)
        samples = [
            _sample(f"S{i:03d}", shore=round(rng.uniform(45, 85), 4), uv=round(rng.uniform(5, 60), 4), rel=round(rng.random(), 4))
            for i in range(120)
        ]
        ref = self.svc.rank_batch(samples, RULE_V2_TIGHT)
        for seed in (1, 7, 99, 12345):
            shuffled = samples[:]
            random.Random(seed).shuffle(shuffled)
            other = self.svc.rank_batch(shuffled, RULE_V2_TIGHT)
            self.assertEqual(compute_ranking_digest(ref.ranking), compute_ranking_digest(other.ranking))

    def test_shard_merge_matches_whole_batch_with_large_offsets(self) -> None:
        rng = random.Random(77)
        samples = []
        for i in range(160):
            # Deliberately include huge-offset hardness values to stress cancellation paths.
            huge = 1e9 if i % 17 == 0 else 0.0
            samples.append(
                _sample(
                    f"S{i:04d}",
                    shard=f"shard-{i % 4}",
                    shore=round(60.0 + huge + rng.uniform(-8, 8), 6),
                    uv=round(rng.uniform(0, 80), 6),
                    rel=round(rng.random(), 6),
                )
            )
        whole = self.svc.rank_batch(samples, RULE_V1)
        sharded = self.svc.shard_stream_rank(samples, RULE_V1, "B1", ["shard-0", "shard-1", "shard-2", "shard-3"])
        self.assertEqual(compute_ranking_digest(whole.ranking), compute_ranking_digest(sharded.ranking))
        self.assertEqual(whole.qualified_count, sharded.qualified_count)
        self.assertEqual(whole.rejected_sample_ids, sharded.rejected_sample_ids)

    def test_shard_fragments_arrive_out_of_order_and_top_k_bounded(self) -> None:
        rng = random.Random(5)
        samples = [
            _sample(
                f"S{i:04d}",
                shard=f"shard-{i % 3}",
                shore=round(rng.uniform(55, 75), 4),
                uv=round(rng.uniform(20, 60), 4),
                rel=round(rng.random(), 4),
            )
            for i in range(90)
        ]
        whole = self.svc.rank_batch(samples, RULE_V1)
        fragments = []
        for sid in ("shard-2", "shard-0", "shard-1"):  # deliberately reversed arrival
            frag = self.svc.rank_shard(
                [s for s in samples if s.shard_id == sid], RULE_V1, "B1", sid, top_k=10
            )
            fragments.append(frag)
            self.assertLessEqual(len(frag.qualified), 10)
        merged = self.svc.merge_shards(fragments, RULE_V1, top_k=10)
        self.assertEqual([r.sample_id for r in merged.ranking[:10]], [r.sample_id for r in whole.ranking[:10]])
        self.assertEqual(merged.total_samples, whole.total_samples)
        self.assertEqual(merged.rejected_count, whole.rejected_count)

    def test_threshold_change_moves_ranking(self) -> None:
        samples = [
            _sample("OK", shore=65.0, uv=30.0, rel=0.6),
            _sample("EDGE-HARD", shore=52.0, uv=40.0, rel=0.95),
            _sample("EDGE-UV", shore=65.0, uv=20.0, rel=0.9),
        ]
        r1 = self.svc.rank_batch(samples, RULE_V1)
        r2 = self.svc.rank_batch(samples, RULE_V2_TIGHT)
        self.assertEqual(r1.qualified_count, 3)
        self.assertEqual(r2.qualified_count, 1)
        self.assertNotEqual(compute_ranking_digest(r1.ranking), compute_ranking_digest(r2.ranking))
        self.assertEqual(r2.ranking[0].sample_id, "OK")


if __name__ == "__main__":
    unittest.main()
