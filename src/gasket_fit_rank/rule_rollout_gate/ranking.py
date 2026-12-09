"""Deterministic inspection qualification, ranking, and bounded-memory shard merging."""

from __future__ import annotations

import hashlib
import heapq
from typing import Iterable, Sequence

from gasket_fit_rank.rule_rollout_gate.contracts import (
    BatchRankingReport,
    InspectionRuleSpec,
    InspectionSample,
    RankedSample,
    ShardRankingResult,
)

# Ranking tie-breakers are fully explicit so any arrival order, shard split, or large
# feature offset reproduces the exact same ordered sequence as the whole-batch run.
_RANK_KEY = (
    "qualified_desc",
    "fit_relevance_desc",
    "uv_aging_margin_desc",
    "shore_hardness_asc",
    "sample_id_asc",
)


def _qualify(sample: InspectionSample, rule: InspectionRuleSpec) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    if sample.shore_hardness < rule.shore_hardness_min:
        reasons.append("shore_hardness_below_min")
    if sample.shore_hardness > rule.shore_hardness_max:
        reasons.append("shore_hardness_above_max")
    if sample.uv_aging_margin < rule.uv_aging_margin_min:
        reasons.append("uv_aging_margin_below_min")
    return (not reasons), tuple(reasons)


def _sort_key(ranked: RankedSample) -> tuple:
    # heapq is a min-heap, so descending columns are negated; booleans sort False<True.
    return (
        0 if ranked.qualified else 1,
        -float(ranked.fit_relevance),
        -float(ranked.uv_aging_margin),
        float(ranked.shore_hardness),
        ranked.sample_id,
    )


def _ranked_from_sample(sample: InspectionSample, rule: InspectionRuleSpec) -> RankedSample:
    qualified, reasons = _qualify(sample, rule)
    return RankedSample(
        sample_id=sample.sample_id,
        shard_id=sample.shard_id,
        qualified=qualified,
        reject_reasons=reasons,
        shore_hardness=float(sample.shore_hardness),
        uv_aging_margin=float(sample.uv_aging_margin),
        fit_relevance=float(sample.fit_relevance),
        rank=-1,
    )


def compute_ranking_digest(ranked: Sequence[RankedSample]) -> str:
    """Canonical SHA-256 over the full ordered ranking, used for shard/whole-batch parity."""
    encoded = "\n".join(
        "|".join(
            (
                str(r.rank),
                r.sample_id,
                r.shard_id,
                "1" if r.qualified else "0",
                ",".join(r.reject_reasons),
                repr(r.shore_hardness),
                repr(r.uv_aging_margin),
                repr(r.fit_relevance),
            )
        )
        for r in ranked
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_batch_payload_digest(batch_id: str, samples: Sequence[InspectionSample]) -> str:
    """Stable digest of the inspected batch so both rule versions provably see identical data."""
    rows = [
        "|".join(
            (
                s.sample_id,
                s.batch_id,
                s.shard_id,
                repr(float(s.shore_hardness)),
                repr(float(s.uv_aging_margin)),
                repr(float(s.compression_set_pct)),
                repr(float(s.wind_load_kpa)),
                repr(float(s.fit_relevance)),
                str(int(s.event_ts_ms)),
            )
        )
        for s in samples
    ]
    raw = (batch_id + "\n" + "\n".join(rows)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class RuleRankingService:
    """Applies one inspection rule to samples and produces order-invariant rankings."""

    RANK_KEY = _RANK_KEY

    def qualify_sample(self, sample: InspectionSample, rule: InspectionRuleSpec):
        return _qualify(sample, rule)

    def rank_batch(
        self,
        samples: Sequence[InspectionSample],
        rule: InspectionRuleSpec,
        batch_id: str | None = None,
    ) -> BatchRankingReport:
        """Rank a whole batch deterministically regardless of input arrival order."""
        if not samples:
            return BatchRankingReport(
                batch_id=batch_id or "",
                rule_id=rule.rule_id,
                total_samples=0,
                qualified_count=0,
                rejected_count=0,
                qualified_ratio=0.0,
                ranking=(),
                rejected_sample_ids=(),
            )
        resolved_batch = batch_id or samples[0].batch_id
        ranked = [_ranked_from_sample(s, rule) for s in samples]
        ranked.sort(key=_sort_key)
        final = tuple(
            RankedSample(
                sample_id=r.sample_id,
                shard_id=r.shard_id,
                qualified=r.qualified,
                reject_reasons=r.reject_reasons,
                shore_hardness=r.shore_hardness,
                uv_aging_margin=r.uv_aging_margin,
                fit_relevance=r.fit_relevance,
                rank=idx + 1,
            )
            for idx, r in enumerate(ranked)
        )
        qualified = tuple(r for r in final if r.qualified)
        rejected = tuple(r for r in final if not r.qualified)
        total = len(final)
        return BatchRankingReport(
            batch_id=resolved_batch,
            rule_id=rule.rule_id,
            total_samples=total,
            qualified_count=len(qualified),
            rejected_count=len(rejected),
            qualified_ratio=len(qualified) / total,
            ranking=final,
            rejected_sample_ids=tuple(r.sample_id for r in rejected),
        )

    def rank_shard(
        self,
        shard_samples: Sequence[InspectionSample],
        rule: InspectionRuleSpec,
        batch_id: str,
        shard_id: str,
        top_k: int | None = None,
    ) -> ShardRankingResult:
        """Produce a bounded-size shard fragment keeping only the top-K qualified candidates.

        Rejected samples are retained in full because the rollout gate must know every
        rejection reason; the qualified list is capped so peak memory stays bounded for
        high-fan-out shards. Merge reconstructs the exact whole-batch qualified order.
        """
        ranked = sorted((_ranked_from_sample(s, rule) for s in shard_samples), key=_sort_key)
        qualified_all = [r for r in ranked if r.qualified]
        rejected = tuple(r for r in ranked if not r.qualified)
        if top_k is None or top_k >= len(qualified_all):
            qualified_kept = tuple(qualified_all)
        else:
            # Only globally-top candidates can survive the heap merge, so drop the tail.
            qualified_kept = tuple(qualified_all[:top_k])
        return ShardRankingResult(
            shard_id=shard_id,
            batch_id=batch_id,
            rule_id=rule.rule_id,
            top_k=top_k if top_k is not None else len(qualified_all),
            qualified=qualified_kept,
            rejected=rejected,
            total_in_shard=len(ranked),
            qualified_in_shard=len(qualified_all),
            rejected_in_shard=len(rejected),
        )

    def merge_shards(
        self,
        shard_results: Sequence[ShardRankingResult],
        rule: InspectionRuleSpec,
        top_k: int | None = None,
    ) -> BatchRankingReport:
        """Merge out-of-order shard fragments into the identical whole-batch ranking.

        A k-way heap merge over the per-shard sorted fragments yields the same sequence
        as sorting the full batch, while holding only O(sum fragment sizes) entries and
        never materializing the cross-product of shards.
        """
        if not shard_results:
            return BatchRankingReport(
                batch_id="",
                rule_id=rule.rule_id,
                total_samples=0,
                qualified_count=0,
                rejected_count=0,
                qualified_ratio=0.0,
                ranking=(),
                rejected_sample_ids=(),
            )
        batch_id = shard_results[0].batch_id
        for frag in shard_results:
            if frag.rule_id != rule.rule_id:
                raise ValueError(
                    f"shard rule {frag.rule_id} does not match merge rule {rule.rule_id}"
                )
            if frag.batch_id != batch_id:
                raise ValueError("cannot merge shard fragments from different batches")

        heap: list[tuple[tuple, int, RankedSample]] = []
        iterators = []
        for src_idx, frag in enumerate(shard_results):
            it = iter(frag.qualified)
            iterators.append(it)
            try:
                first = next(it)
                heapq.heappush(heap, (_sort_key(first), src_idx, first))
            except StopIteration:
                pass

        merged_qualified: list[RankedSample] = []
        emitted = 0
        while heap:
            _, src_idx, item = heapq.heappop(heap)
            if top_k is None or emitted < top_k:
                merged_qualified.append(item)
                emitted += 1
            nxt = next(iterators[src_idx], None)
            if nxt is not None:
                heapq.heappush(heap, (_sort_key(nxt), src_idx, nxt))

        all_rejected = [r for frag in shard_results for r in frag.rejected]
        all_rejected.sort(key=_sort_key)
        total = sum(frag.total_in_shard for frag in shard_results)
        qualified_total = sum(frag.qualified_in_shard for frag in shard_results)
        rejected_total = sum(frag.rejected_in_shard for frag in shard_results)

        ordered = merged_qualified + all_rejected
        final = tuple(
            RankedSample(
                sample_id=r.sample_id,
                shard_id=r.shard_id,
                qualified=r.qualified,
                reject_reasons=r.reject_reasons,
                shore_hardness=r.shore_hardness,
                uv_aging_margin=r.uv_aging_margin,
                fit_relevance=r.fit_relevance,
                rank=idx + 1,
            )
            for idx, r in enumerate(ordered)
        )
        return BatchRankingReport(
            batch_id=batch_id,
            rule_id=rule.rule_id,
            total_samples=total,
            qualified_count=qualified_total,
            rejected_count=rejected_total,
            qualified_ratio=(qualified_total / total) if total else 0.0,
            ranking=final,
            rejected_sample_ids=tuple(r.sample_id for r in all_rejected),
        )

    def shard_stream_rank(
        self,
        samples: Iterable[InspectionSample],
        rule: InspectionRuleSpec,
        batch_id: str,
        shard_ids: Sequence[str],
        top_k: int | None = None,
    ) -> BatchRankingReport:
        """Convenience helper: split samples by shard, rank fragments, then heap-merge."""
        buckets: dict[str, list[InspectionSample]] = {sid: [] for sid in shard_ids}
        orphan: list[InspectionSample] = []
        for sample in samples:
            if sample.shard_id in buckets:
                buckets[sample.shard_id].append(sample)
            else:
                orphan.append(sample)
        fragments = [
            self.rank_shard(buckets[sid], rule, batch_id, sid, top_k=top_k)
            for sid in shard_ids
            if buckets[sid]
        ]
        if orphan:
            fragments.append(
                self.rank_shard(orphan, rule, batch_id, "shard-orphan", top_k=top_k)
            )
        return self.merge_shards(fragments, rule, top_k=top_k)
