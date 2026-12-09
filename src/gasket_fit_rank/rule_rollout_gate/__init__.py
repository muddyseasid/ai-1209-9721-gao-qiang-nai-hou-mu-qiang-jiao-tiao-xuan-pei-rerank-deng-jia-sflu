"""Inspection-rule shadow trials, deterministic ranking, and automatic rollout governance."""

from gasket_fit_rank.rule_rollout_gate.contracts import (
    BatchRankingReport,
    InspectionRuleSpec,
    InspectionSample,
    PromotionDecision,
    PromotionGateConfig,
    PromotionResult,
    RankedSample,
    RuleComparison,
    RuleValidationError,
    RuleVersionConflictError,
    RuleVersionRecord,
    RuleVersionStateError,
    ShardRankingResult,
    TrialRunRecord,
)
from gasket_fit_rank.rule_rollout_gate.gate import PromotionGateService
from gasket_fit_rank.rule_rollout_gate.ledger import RuleRolloutLedger
from gasket_fit_rank.rule_rollout_gate.ranking import (
    RuleRankingService,
    compute_batch_payload_digest,
    compute_ranking_digest,
)
from gasket_fit_rank.rule_rollout_gate.service import RuleRolloutService
from gasket_fit_rank.rule_rollout_gate.trial import RuleTrialService

__all__ = [
    "BatchRankingReport",
    "InspectionRuleSpec",
    "InspectionSample",
    "PromotionDecision",
    "PromotionGateConfig",
    "PromotionGateService",
    "PromotionResult",
    "RankedSample",
    "RuleComparison",
    "RuleRankingService",
    "RuleRolloutLedger",
    "RuleRolloutService",
    "RuleTrialService",
    "RuleValidationError",
    "RuleVersionConflictError",
    "RuleVersionRecord",
    "RuleVersionStateError",
    "ShardRankingResult",
    "TrialRunRecord",
    "compute_batch_payload_digest",
    "compute_ranking_digest",
]
