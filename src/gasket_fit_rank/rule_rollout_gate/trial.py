"""Shadow-trial comparison: baseline vs candidate rule over the exact same inspection batch."""

from __future__ import annotations

from typing import Sequence

from gasket_fit_rank.rule_rollout_gate.contracts import (
    BatchRankingReport,
    InspectionRuleSpec,
    InspectionSample,
    RuleComparison,
)
from gasket_fit_rank.rule_rollout_gate.ranking import (
    RuleRankingService,
    compute_batch_payload_digest,
    compute_ranking_digest,
)


class RuleTrialService:
    """Runs both rule versions against one batch without touching the formal WAL ledger."""

    def __init__(self, ranking_service: RuleRankingService | None = None) -> None:
        self._ranking = ranking_service or RuleRankingService()

    def run_trial(
        self,
        samples: Sequence[InspectionSample],
        baseline_rule: InspectionRuleSpec,
        candidate_rule: InspectionRuleSpec,
        batch_id: str | None = None,
        top_k: int | None = None,
    ) -> tuple[BatchRankingReport, BatchRankingReport, RuleComparison]:
        """Evaluate both rules on the identical samples and diff qualification and order."""
        if not samples:
            raise ValueError("at least one inspection sample is required for a trial")
        resolved_batch = batch_id or samples[0].batch_id
        digest = compute_batch_payload_digest(resolved_batch, samples)

        baseline_report = self._ranking.rank_batch(samples, baseline_rule, resolved_batch)
        candidate_report = self._ranking.rank_batch(samples, candidate_rule, resolved_batch)

        comparison = self.compare_reports(baseline_report, candidate_report, digest, top_k=top_k)
        return baseline_report, candidate_report, comparison

    def compare_reports(
        self,
        baseline_report: BatchRankingReport,
        candidate_report: BatchRankingReport,
        payload_digest: str | None = None,
        top_k: int | None = None,
    ) -> RuleComparison:
        """Diff two ranking reports produced from the same batch payload."""
        if baseline_report.batch_id != candidate_report.batch_id:
            raise ValueError("comparison requires reports from the same batch")
        digest = payload_digest or ""
        base_qualified = {r.sample_id for r in baseline_report.ranking if r.qualified}
        cand_qualified = {r.sample_id for r in candidate_report.ranking if r.qualified}

        newly_rejected = tuple(sorted(base_qualified - cand_qualified))
        newly_qualified = tuple(sorted(cand_qualified - base_qualified))

        base_order = [r.sample_id for r in baseline_report.ranking]
        cand_order = [r.sample_id for r in candidate_report.ranking]
        limit = top_k or max(len(base_order), len(cand_order))
        base_top = tuple(base_order[:limit])
        cand_top = tuple(cand_order[:limit])
        order_changed = sum(
            1 for idx in range(min(len(base_top), len(cand_top))) if base_top[idx] != cand_top[idx]
        )
        if len(base_top) != len(cand_top):
            order_changed += abs(len(base_top) - len(cand_top))

        return RuleComparison(
            batch_id=baseline_report.batch_id,
            baseline_rule_id=baseline_report.rule_id,
            candidate_rule_id=candidate_report.rule_id,
            payload_digest=digest,
            total_samples=baseline_report.total_samples,
            baseline_qualified=baseline_report.qualified_count,
            candidate_qualified=candidate_report.qualified_count,
            newly_rejected=newly_rejected,
            newly_qualified=newly_qualified,
            baseline_rejected=baseline_report.rejected_sample_ids,
            candidate_rejected=candidate_report.rejected_sample_ids,
            baseline_top_order=base_top,
            candidate_top_order=cand_top,
            order_changed_positions=order_changed,
            ranking_digest_equal=compute_ranking_digest(baseline_report.ranking)
            == compute_ranking_digest(candidate_report.ranking),
        )
