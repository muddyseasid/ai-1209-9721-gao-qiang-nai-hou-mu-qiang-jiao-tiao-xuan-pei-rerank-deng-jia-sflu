"""Automatic promotion gate: the system decides when a candidate rule may take over."""

from __future__ import annotations

from typing import Sequence

from gasket_fit_rank.rule_rollout_gate.contracts import (
    PromotionDecision,
    PromotionGateConfig,
    RuleComparison,
    RuleVersionRecord,
)
from gasket_fit_rank.rule_rollout_gate.ledger import RuleRolloutLedger


class PromotionGateService:
    """Aggregates shadow-trial comparisons and emits a deterministic promote/keep verdict."""

    def __init__(
        self,
        ledger: RuleRolloutLedger,
        config: PromotionGateConfig | None = None,
    ) -> None:
        self._ledger = ledger
        self._config = config or PromotionGateConfig()

    def evaluate(
        self,
        candidate: RuleVersionRecord,
        baseline: RuleVersionRecord,
        comparisons: Sequence[RuleComparison],
    ) -> PromotionDecision:
        """Decide switch timing from trial evidence; defaults keep the baseline on any doubt."""
        cfg = self._config
        reasons: list[str] = []

        if candidate.status != "candidate":
            reasons.append(f"candidate_status_is_{candidate.status}")
        distinct_batches = {c.batch_id for c in comparisons}
        trial_batches = len(distinct_batches)
        total_samples = sum(c.total_samples for c in comparisons)
        base_qualified_total = sum(c.baseline_qualified for c in comparisons)
        cand_qualified_total = sum(c.candidate_qualified for c in comparisons)
        newly_rejected_total = sum(len(c.newly_rejected) for c in comparisons)
        newly_qualified_total = sum(len(c.newly_qualified) for c in comparisons)
        order_churn_total = sum(c.order_changed_positions for c in comparisons)

        qualified_ratio_drop = (
            (base_qualified_total - cand_qualified_total) / base_qualified_total
            if base_qualified_total > 0
            else 0.0
        )
        newly_rejected_ratio = (
            newly_rejected_total / total_samples if total_samples > 0 else 0.0
        )
        order_churn_ratio = (
            order_churn_total / total_samples if total_samples > 0 else 0.0
        )

        if trial_batches < cfg.min_trial_batches:
            reasons.append(
                f"insufficient_trial_batches:{trial_batches}<{cfg.min_trial_batches}"
            )
        if total_samples < cfg.min_total_samples:
            reasons.append(
                f"insufficient_sample_volume:{total_samples}<{cfg.min_total_samples}"
            )
        if qualified_ratio_drop > cfg.max_qualified_ratio_drop:
            # Too many qualified strips blocked: procurement would stall waiting on resupply.
            reasons.append(
                f"qualified_ratio_drop_exceeds_procurement_tolerance:"
                f"{qualified_ratio_drop:.4f}>{cfg.max_qualified_ratio_drop}"
            )
        if newly_rejected_ratio > cfg.max_newly_rejected_ratio:
            reasons.append(
                f"newly_rejected_ratio_exceeds_tolerance:"
                f"{newly_rejected_ratio:.4f}>{cfg.max_newly_rejected_ratio}"
            )
        if cfg.forbid_newly_qualified and newly_qualified_total > 0:
            # Switching early would release strips the proven baseline had rejected as
            # non-durable; weathering risk outweighs procurement speed until evidence lands.
            reasons.append(
                f"candidate_releases_baseline_rejected_strips:{newly_qualified_total}"
            )
        if order_churn_ratio > cfg.max_order_churn_ratio:
            reasons.append(
                f"ranking_churn_exceeds_tolerance:"
                f"{order_churn_ratio:.4f}>{cfg.max_order_churn_ratio}"
            )

        satisfied = not reasons
        return PromotionDecision(
            candidate_rule_id=candidate.rule_id,
            baseline_rule_id=baseline.rule_id,
            decision="promote" if satisfied else "keep_baseline",
            satisfied=satisfied,
            trial_batches=trial_batches,
            total_samples=total_samples,
            reasons=tuple(reasons),
            metrics={
                "baseline_qualified_total": base_qualified_total,
                "candidate_qualified_total": cand_qualified_total,
                "qualified_ratio_drop": round(qualified_ratio_drop, 12),
                "newly_rejected_total": newly_rejected_total,
                "newly_qualified_total": newly_qualified_total,
                "newly_rejected_ratio": round(newly_rejected_ratio, 12),
                "order_churn_positions": order_churn_total,
                "order_churn_ratio": round(order_churn_ratio, 12),
                "min_trial_batches": cfg.min_trial_batches,
                "min_total_samples": cfg.min_total_samples,
                "max_qualified_ratio_drop": cfg.max_qualified_ratio_drop,
            },
        )
