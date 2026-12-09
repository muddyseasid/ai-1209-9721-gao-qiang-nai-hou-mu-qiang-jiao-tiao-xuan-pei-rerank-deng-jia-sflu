"""Facade orchestrating shadow trials, automatic gating, and atomic rule rollout."""

from __future__ import annotations

from typing import Any, Sequence

from gasket_fit_rank.rule_rollout_gate.contracts import (
    BatchRankingReport,
    InspectionRuleSpec,
    InspectionSample,
    PromotionDecision,
    PromotionGateConfig,
    PromotionResult,
    RuleComparison,
    RuleVersionRecord,
    TrialRunRecord,
)
from gasket_fit_rank.rule_rollout_gate.gate import PromotionGateService
from gasket_fit_rank.rule_rollout_gate.ledger import RuleRolloutLedger
from gasket_fit_rank.rule_rollout_gate.ranking import (
    RuleRankingService,
    compute_batch_payload_digest,
    compute_ranking_digest,
)
from gasket_fit_rank.rule_rollout_gate.trial import RuleTrialService


class RuleRolloutService:
    """Application entry point for inspection-rule trials and version governance."""

    def __init__(
        self,
        ledger: RuleRolloutLedger | None = None,
        gate_config: PromotionGateConfig | None = None,
    ) -> None:
        self.ledger = ledger or RuleRolloutLedger(":memory:")
        self.ranking = RuleRankingService()
        self.trial = RuleTrialService(self.ranking)
        self.gate = PromotionGateService(self.ledger, gate_config)
        self._comparisons: dict[str, list[RuleComparison]] = {}

    def close(self) -> None:
        self.ledger.close()

    # ------------------------------------------------------------- registration
    def seed_default_rule(self, spec: InspectionRuleSpec) -> RuleVersionRecord:
        """Activate the first rule revision when the rollout ledger is empty."""
        try:
            return self.ledger.get_active_rule()
        except Exception:
            return self.ledger.register_candidate(spec, activate=True)

    def register_candidate(self, spec: InspectionRuleSpec) -> RuleVersionRecord:
        return self.ledger.register_candidate(spec, activate=False)

    def get_active_rule(self) -> RuleVersionRecord:
        return self.ledger.get_active_rule()

    # ------------------------------------------------------------------ trials
    def run_shadow_trial(
        self,
        samples: Sequence[InspectionSample],
        candidate_revision: int,
        candidate_spec: InspectionRuleSpec,
        batch_id: str | None = None,
        top_k: int | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run baseline and candidate on the same batch; trial rows never enter the WAL ledger."""
        if not samples:
            raise ValueError("at least one inspection sample is required for a trial")
        resolved_batch = batch_id or samples[0].batch_id
        baseline_record = self.ledger.get_active_rule()
        candidate_record = self.ledger.assert_candidate_current(
            candidate_spec.rule_id, candidate_revision
        )
        digest = compute_batch_payload_digest(resolved_batch, samples)

        baseline_report, candidate_report, comparison = self.trial.run_trial(
            samples,
            baseline_record.spec,
            candidate_record.spec,
            batch_id=resolved_batch,
            top_k=top_k,
        )
        self._comparisons.setdefault(candidate_spec.rule_id, []).append(comparison)

        trial_rows: dict[str, TrialRunRecord] = {}
        if persist:
            trial_rows["baseline"] = self.ledger.record_trial(
                trial_id=f"trial-{resolved_batch}-{baseline_record.rule_id}-r{baseline_record.revision}",
                batch_id=resolved_batch,
                record=baseline_record,
                payload_digest=digest,
                total_samples=baseline_report.total_samples,
                qualified_count=baseline_report.qualified_count,
                rejected_count=baseline_report.rejected_count,
                ranking_digest=compute_ranking_digest(baseline_report.ranking),
            )
            trial_rows["candidate"] = self.ledger.record_trial(
                trial_id=f"trial-{resolved_batch}-{candidate_record.rule_id}-r{candidate_record.revision}",
                batch_id=resolved_batch,
                record=candidate_record,
                payload_digest=digest,
                total_samples=candidate_report.total_samples,
                qualified_count=candidate_report.qualified_count,
                rejected_count=candidate_report.rejected_count,
                ranking_digest=compute_ranking_digest(candidate_report.ranking),
            )
        return {
            "payload_digest": digest,
            "baseline_report": baseline_report,
            "candidate_report": candidate_report,
            "comparison": comparison,
            "trial_rows": trial_rows,
        }

    def get_comparisons(self, candidate_rule_id: str) -> list[RuleComparison]:
        return list(self._comparisons.get(candidate_rule_id, []))

    # ------------------------------------------------------------ promotion
    def evaluate_promotion(
        self,
        candidate_rule_id: str,
        candidate_revision: int,
        comparisons: Sequence[RuleComparison] | None = None,
    ) -> PromotionDecision:
        baseline = self.ledger.get_active_rule()
        candidate = self.ledger.get_rule_revision(candidate_rule_id, candidate_revision)
        evidence = list(comparisons) if comparisons is not None else self.get_comparisons(candidate_rule_id)
        return self.gate.evaluate(candidate, baseline, evidence)

    def promote_if_passed(
        self,
        candidate_rule_id: str,
        candidate_revision: int,
        comparisons: Sequence[RuleComparison] | None = None,
    ) -> dict[str, Any]:
        """Atomic switch: gate first, then activate; failure leaves the old rule active."""
        baseline_before = self.ledger.get_active_rule()
        # Reject replays of superseded/active/rejected revisions before spending gate work.
        candidate_record = self.ledger.assert_candidate_current(candidate_rule_id, candidate_revision)
        decision = self.evaluate_promotion(candidate_rule_id, candidate_revision, comparisons)
        if not decision.satisfied:
            return {"decision": decision, "promotion": None, "active_rule_id": baseline_before.rule_id}
        promotion = self.ledger.activate_candidate(
            rule_id=candidate_record.rule_id,
            expected_revision=candidate_record.revision,
            expected_active_revision=baseline_before.revision,
        )
        self._comparisons.pop(candidate_rule_id, None)
        return {"decision": decision, "promotion": promotion, "active_rule_id": promotion.activated_rule_id}

    def reject_candidate(self, candidate_rule_id: str, candidate_revision: int) -> RuleVersionRecord:
        return self.ledger.reject_candidate(candidate_rule_id, candidate_revision)

    # ------------------------------------------------------------- shard parity helper
    def shard_trial_parity(
        self,
        samples: Sequence[InspectionSample],
        rule: InspectionRuleSpec,
        shard_ids: Sequence[str],
        top_k: int | None = None,
    ) -> tuple[BatchRankingReport, BatchRankingReport, bool]:
        """Whole-batch vs shard-stream ranking; returns both reports and exact-equality flag."""
        batch_id = samples[0].batch_id if samples else ""
        whole = self.ranking.rank_batch(samples, rule, batch_id)
        sharded = self.ranking.shard_stream_rank(samples, rule, batch_id, shard_ids, top_k=top_k)
        equal = (
            compute_ranking_digest(whole.ranking) == compute_ranking_digest(sharded.ranking)
            and whole.qualified_count == sharded.qualified_count
            and whole.rejected_sample_ids == sharded.rejected_sample_ids
        )
        return whole, sharded, equal
