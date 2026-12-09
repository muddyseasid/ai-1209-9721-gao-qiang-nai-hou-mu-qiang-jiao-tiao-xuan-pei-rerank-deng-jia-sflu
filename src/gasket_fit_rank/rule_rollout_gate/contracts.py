"""Data contracts for inspection-rule shadow trials, deterministic ranking, and rollout gating."""

from __future__ import annotations

from dataclasses import dataclass, field


class RuleValidationError(ValueError):
    """Raised when an inspection rule specification carries invalid or malformed thresholds."""


class RuleVersionConflictError(RuntimeError):
    """Raised on optimistic-lock mismatch or replayed promotion requests against a stale rule revision."""


class RuleVersionStateError(RuntimeError):
    """Raised when an operation targets a rule version in an incompatible lifecycle state."""


@dataclass(frozen=True)
class InspectionRuleSpec:
    """Acceptance thresholds for EPDM strip lab-inspection batches.

    A sample is qualified exactly when its Shore A hardness lies within the inclusive
    ``[shore_hardness_min, shore_hardness_max]`` band AND its UV aging margin is at
    least ``uv_aging_margin_min``. Tightening either boundary changes qualification
    outcomes and therefore the deterministic recommendation ranking.
    """

    rule_id: str
    shore_hardness_min: float
    shore_hardness_max: float
    uv_aging_margin_min: float
    description: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id or not str(self.rule_id).strip():
            raise RuleValidationError("rule_id is required")
        lo = float(self.shore_hardness_min)
        hi = float(self.shore_hardness_max)
        uv = float(self.uv_aging_margin_min)
        if not (lo == lo and hi == hi and uv == uv):
            raise RuleValidationError("rule thresholds must be finite")
        if lo < 0.0 or hi < 0.0 or uv < 0.0:
            raise RuleValidationError("rule thresholds must be non-negative")
        if lo > hi:
            raise RuleValidationError(
                f"shore_hardness_min {lo} must be <= shore_hardness_max {hi}"
            )

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "shore_hardness_min": self.shore_hardness_min,
            "shore_hardness_max": self.shore_hardness_max,
            "uv_aging_margin_min": self.uv_aging_margin_min,
            "description": self.description,
        }


@dataclass(frozen=True)
class InspectionSample:
    """One lab-inspection sample (same batch may be replayed under multiple rule versions)."""

    sample_id: str
    batch_id: str
    shore_hardness: float
    uv_aging_margin: float
    compression_set_pct: float = 0.0
    wind_load_kpa: float = 0.0
    fit_relevance: float = 0.0
    shard_id: str = "shard-0"
    event_ts_ms: int = 0

    def __post_init__(self) -> None:
        if not self.sample_id or not str(self.sample_id).strip():
            raise RuleValidationError("sample_id is required")
        if not self.batch_id or not str(self.batch_id).strip():
            raise RuleValidationError("batch_id is required")


@dataclass(frozen=True)
class RankedSample:
    """Sample bound to a qualification verdict and its deterministic ranking position."""

    sample_id: str
    shard_id: str
    qualified: bool
    reject_reasons: tuple[str, ...]
    shore_hardness: float
    uv_aging_margin: float
    fit_relevance: float
    rank: int

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "shard_id": self.shard_id,
            "qualified": self.qualified,
            "reject_reasons": list(self.reject_reasons),
            "shore_hardness": self.shore_hardness,
            "uv_aging_margin": self.uv_aging_margin,
            "fit_relevance": self.fit_relevance,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class BatchRankingReport:
    """Deterministic qualification and ranking outcome for one rule applied to one batch."""

    batch_id: str
    rule_id: str
    total_samples: int
    qualified_count: int
    rejected_count: int
    qualified_ratio: float
    ranking: tuple[RankedSample, ...]
    rejected_sample_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self, include_ranking: bool = True) -> dict:
        out = {
            "batch_id": self.batch_id,
            "rule_id": self.rule_id,
            "total_samples": self.total_samples,
            "qualified_count": self.qualified_count,
            "rejected_count": self.rejected_count,
            "qualified_ratio": round(self.qualified_ratio, 12),
            "rejected_sample_ids": list(self.rejected_sample_ids),
        }
        if include_ranking:
            out["ranking"] = [r.to_dict() for r in self.ranking]
        return out


@dataclass(frozen=True)
class ShardRankingResult:
    """Bounded-memory per-shard ranking fragment to be merged into the whole-batch order."""

    shard_id: str
    batch_id: str
    rule_id: str
    top_k: int
    qualified: tuple[RankedSample, ...]
    rejected: tuple[RankedSample, ...]
    total_in_shard: int
    qualified_in_shard: int
    rejected_in_shard: int


@dataclass(frozen=True)
class RuleVersionRecord:
    """Lifecycle record for one inspection-rule version inside the rollout ledger."""

    rule_id: str
    revision: int
    spec: InspectionRuleSpec
    status: str  # candidate | active | superseded | rejected
    created_at_ms: int
    promoted_at_ms: int | None = None


@dataclass(frozen=True)
class TrialRunRecord:
    """Persisted shadow-trial outcome; trial rows never touch the formal batch/WAL ledger."""

    trial_id: str
    batch_id: str
    rule_id: str
    revision: int
    payload_digest: str
    total_samples: int
    qualified_count: int
    rejected_count: int
    ranking_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class RuleComparison:
    """Side-by-side verdict of baseline and candidate rule over the exact same batch."""

    batch_id: str
    baseline_rule_id: str
    candidate_rule_id: str
    payload_digest: str
    total_samples: int
    baseline_qualified: int
    candidate_qualified: int
    newly_rejected: tuple[str, ...]
    newly_qualified: tuple[str, ...]
    baseline_rejected: tuple[str, ...]
    candidate_rejected: tuple[str, ...]
    baseline_top_order: tuple[str, ...]
    candidate_top_order: tuple[str, ...]
    order_changed_positions: int
    ranking_digest_equal: bool

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "baseline_rule_id": self.baseline_rule_id,
            "candidate_rule_id": self.candidate_rule_id,
            "payload_digest": self.payload_digest,
            "total_samples": self.total_samples,
            "baseline_qualified": self.baseline_qualified,
            "candidate_qualified": self.candidate_qualified,
            "newly_rejected": list(self.newly_rejected),
            "newly_qualified": list(self.newly_qualified),
            "baseline_rejected": list(self.baseline_rejected),
            "candidate_rejected": list(self.candidate_rejected),
            "baseline_top_order": list(self.baseline_top_order),
            "candidate_top_order": list(self.candidate_top_order),
            "order_changed_positions": self.order_changed_positions,
            "ranking_digest_equal": self.ranking_digest_equal,
        }


@dataclass(frozen=True)
class PromotionGateConfig:
    """Guardrails for the automatic switch decision (procurement delay vs weathering risk)."""

    min_trial_batches: int = 3
    min_total_samples: int = 30
    max_qualified_ratio_drop: float = 0.35
    max_newly_rejected_ratio: float = 0.35
    # A candidate that lets any baseline-rejected, non-weathering-durable sample pass is
    # never auto-promoted: switching too early would release non-durable strips.
    forbid_newly_qualified: bool = True
    max_order_churn_ratio: float = 0.80


@dataclass(frozen=True)
class PromotionDecision:
    """System-made rollout verdict explaining why a candidate may or may not take over."""

    candidate_rule_id: str
    baseline_rule_id: str
    decision: str  # promote | keep_baseline
    satisfied: bool
    trial_batches: int
    total_samples: int
    reasons: tuple[str, ...]
    metrics: dict

    def to_dict(self) -> dict:
        return {
            "candidate_rule_id": self.candidate_rule_id,
            "baseline_rule_id": self.baseline_rule_id,
            "decision": self.decision,
            "satisfied": self.satisfied,
            "trial_batches": self.trial_batches,
            "total_samples": self.total_samples,
            "reasons": list(self.reasons),
            "metrics": self.metrics,
        }


@dataclass(frozen=True)
class PromotionResult:
    """Outcome of an atomic candidate activation; old version stays active on failure."""

    activated_rule_id: str
    new_revision: int
    superseded_rule_id: str | None
    status: str
