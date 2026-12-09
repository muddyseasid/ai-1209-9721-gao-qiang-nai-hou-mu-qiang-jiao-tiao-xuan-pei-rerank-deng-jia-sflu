"""SQLite-backed rollout ledger for inspection-rule versions, shadow trials, and promotion."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Sequence

from gasket_fit_rank.rule_rollout_gate.contracts import (
    InspectionRuleSpec,
    PromotionResult,
    RuleVersionConflictError,
    RuleVersionRecord,
    RuleVersionStateError,
    TrialRunRecord,
)


def _spec_to_json(spec: InspectionRuleSpec) -> str:
    return json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _row_to_spec(row: sqlite3.Row) -> InspectionRuleSpec:
    data = json.loads(row["spec_json"])
    return InspectionRuleSpec(
        rule_id=data["rule_id"],
        shore_hardness_min=float(data["shore_hardness_min"]),
        shore_hardness_max=float(data["shore_hardness_max"]),
        uv_aging_margin_min=float(data["uv_aging_margin_min"]),
        description=str(data.get("description", "")),
    )


def _row_to_record(row: sqlite3.Row) -> RuleVersionRecord:
    return RuleVersionRecord(
        rule_id=row["rule_id"],
        revision=int(row["revision"]),
        spec=_row_to_spec(row),
        status=row["status"],
        created_at_ms=int(row["created_at_ms"]),
        promoted_at_ms=(int(row["promoted_at_ms"]) if row["promoted_at_ms"] is not None else None),
    )


class RuleRolloutLedger:
    """Manages rule-version lifecycle and shadow-trial rows, isolated from the WAL ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspection_rule_versions (
                rule_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                spec_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                promoted_at_ms INTEGER,
                PRIMARY KEY (rule_id, revision)
            );
            CREATE TABLE IF NOT EXISTS rule_active_pointer (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active_rule_id TEXT NOT NULL,
                active_revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rule_trial_runs (
                trial_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                payload_digest TEXT NOT NULL,
                total_samples INTEGER NOT NULL,
                qualified_count INTEGER NOT NULL,
                rejected_count INTEGER NOT NULL,
                ranking_digest TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trial_rule_batch ON rule_trial_runs (rule_id, batch_id);
            """
        )

    # ------------------------------------------------------------------ lifecycle
    def register_candidate(
        self,
        spec: InspectionRuleSpec,
        activate: bool = False,
    ) -> RuleVersionRecord:
        """Register a new immutable revision of a rule; existing rows are never mutated."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            rev_row = self._conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS m FROM inspection_rule_versions WHERE rule_id = ?",
                (spec.rule_id,),
            ).fetchone()
            next_rev = int(rev_row["m"]) + 1
            status = "candidate"
            self._conn.execute(
                """INSERT INTO inspection_rule_versions
                   (rule_id, revision, spec_json, status, created_at_ms, promoted_at_ms)
                   VALUES (?, ?, ?, ?, ?, NULL)""",
                (spec.rule_id, next_rev, _spec_to_json(spec), status, now_ms),
            )
            record = self._conn.execute(
                "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
                (spec.rule_id, next_rev),
            ).fetchone()
            if activate:
                self._activate_locked(spec.rule_id, next_rev, now_ms)
                record = self._conn.execute(
                    "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
                    (spec.rule_id, next_rev),
                ).fetchone()
            self._conn.execute("COMMIT;")
            return _row_to_record(record)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def _activate_locked(self, rule_id: str, revision: int, now_ms: int) -> None:
        target = self._conn.execute(
            "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
            (rule_id, revision),
        ).fetchone()
        if target is None:
            raise RuleVersionStateError(f"rule {rule_id} revision {revision} is not registered")
        pointer = self._conn.execute(
            "SELECT * FROM rule_active_pointer WHERE singleton_id = 1"
        ).fetchone()
        previous_id = pointer["active_rule_id"] if pointer is not None else None
        if previous_id is not None:
            # Every prior active row is superseded, including an earlier revision of the
            # same rule_id, so stale revisions can never be replayed after a switch.
            self._conn.execute(
                "UPDATE inspection_rule_versions SET status = 'superseded' "
                "WHERE status = 'active'"
            )
        self._conn.execute(
            "UPDATE inspection_rule_versions SET status = 'active', promoted_at_ms = ? "
            "WHERE rule_id = ? AND revision = ?",
            (now_ms, rule_id, revision),
        )
        self._conn.execute(
            """INSERT INTO rule_active_pointer (singleton_id, active_rule_id, active_revision)
               VALUES (1, ?, ?)
               ON CONFLICT(singleton_id) DO UPDATE SET
                   active_rule_id = excluded.active_rule_id,
                   active_revision = excluded.active_revision""",
            (rule_id, revision),
        )

    def activate_candidate(
        self,
        rule_id: str,
        expected_revision: int,
        expected_active_revision: int | None = None,
    ) -> PromotionResult:
        """Atomically promote a candidate; on any failure the previous active rule survives."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            pointer = self._conn.execute(
                "SELECT * FROM rule_active_pointer WHERE singleton_id = 1"
            ).fetchone()
            if pointer is None:
                raise RuleVersionStateError("no active inspection rule exists yet")
            previous_id = pointer["active_rule_id"]
            previous_rev = int(pointer["active_revision"])
            if expected_active_revision is not None and previous_rev != expected_active_revision:
                raise RuleVersionConflictError(
                    f"active pointer revision {previous_rev} does not match expected {expected_active_revision}"
                )
            target = self._conn.execute(
                "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
                (rule_id, expected_revision),
            ).fetchone()
            if target is None:
                raise RuleVersionStateError(
                    f"rule {rule_id} revision {expected_revision} is not registered"
                )
            if target["status"] == "candidate":
                pass
            elif target["status"] == "active":
                raise RuleVersionStateError(
                    f"rule {rule_id} revision {expected_revision} is already active; promotion replay rejected"
                )
            else:
                raise RuleVersionStateError(
                    f"rule {rule_id} revision {expected_revision} is {target['status']} and cannot activate"
                )
            now_ms = int(time.time() * 1000)
            self._activate_locked(rule_id, expected_revision, now_ms)
            new_max_rev_row = self._conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS m FROM inspection_rule_versions"
            ).fetchone()
            self._conn.execute("COMMIT;")
            return PromotionResult(
                activated_rule_id=rule_id,
                new_revision=int(new_max_rev_row["m"]),
                superseded_rule_id=previous_id if previous_id != rule_id else None,
                status="activated",
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def reject_candidate(self, rule_id: str, revision: int, reason: str = "gate_blocked") -> RuleVersionRecord:
        """Mark a candidate rejected so it can never be activated or replayed later."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
                (rule_id, revision),
            ).fetchone()
            if row is None:
                raise RuleVersionStateError(f"rule {rule_id} revision {revision} is not registered")
            if row["status"] == "active":
                raise RuleVersionStateError("cannot reject the currently active rule")
            self._conn.execute(
                "UPDATE inspection_rule_versions SET status = 'rejected' WHERE rule_id = ? AND revision = ?",
                (rule_id, revision),
            )
            updated = self._conn.execute(
                "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
                (rule_id, revision),
            ).fetchone()
            self._conn.execute("COMMIT;")
            return _row_to_record(updated)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    # -------------------------------------------------------------------- reads
    def get_active_rule(self) -> RuleVersionRecord:
        pointer = self._conn.execute(
            "SELECT * FROM rule_active_pointer WHERE singleton_id = 1"
        ).fetchone()
        if pointer is None:
            raise RuleVersionStateError("no active inspection rule registered")
        row = self._conn.execute(
            "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
            (pointer["active_rule_id"], pointer["active_revision"]),
        ).fetchone()
        if row is None:
            raise RuleVersionStateError("active pointer references a missing rule revision")
        return _row_to_record(row)

    def get_rule_revision(self, rule_id: str, revision: int) -> RuleVersionRecord:
        row = self._conn.execute(
            "SELECT * FROM inspection_rule_versions WHERE rule_id = ? AND revision = ?",
            (rule_id, revision),
        ).fetchone()
        if row is None:
            raise RuleVersionStateError(f"rule {rule_id} revision {revision} not found")
        return _row_to_record(row)

    def list_rule_versions(self, rule_id: str | None = None) -> list[RuleVersionRecord]:
        if rule_id is None:
            rows = self._conn.execute(
                "SELECT * FROM inspection_rule_versions ORDER BY created_at_ms, rule_id, revision"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM inspection_rule_versions WHERE rule_id = ? ORDER BY revision",
                (rule_id,),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def assert_candidate_current(self, rule_id: str, revision: int) -> RuleVersionRecord:
        """Gate used by trial/promotion callers: reject superseded, active-old, or replayed rows."""
        record = self.get_rule_revision(rule_id, revision)
        if record.status != "candidate":
            raise RuleVersionStateError(
                f"rule {rule_id} revision {revision} is {record.status}; only candidate revisions are accepted"
            )
        active = self.get_active_rule()
        if active.rule_id == rule_id and active.revision >= revision:
            raise RuleVersionConflictError(
                f"stale replay: rule {rule_id} revision {revision} is not newer than active {active.revision}"
            )
        return record

    # -------------------------------------------------------------- trial rows
    def record_trial(
        self,
        trial_id: str,
        batch_id: str,
        record: RuleVersionRecord,
        payload_digest: str,
        total_samples: int,
        qualified_count: int,
        rejected_count: int,
        ranking_digest: str,
    ) -> TrialRunRecord:
        """Persist a shadow-trial row; idempotent on trial_id and digest-bound against tampering."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT * FROM rule_trial_runs WHERE trial_id = ?", (trial_id,)
            ).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise RuleVersionConflictError(
                        f"trial_id {trial_id} replayed with a different batch payload digest"
                    )
                self._conn.execute("COMMIT;")
                return TrialRunRecord(
                    trial_id=existing["trial_id"],
                    batch_id=existing["batch_id"],
                    rule_id=existing["rule_id"],
                    revision=int(existing["revision"]),
                    payload_digest=existing["payload_digest"],
                    total_samples=int(existing["total_samples"]),
                    qualified_count=int(existing["qualified_count"]),
                    rejected_count=int(existing["rejected_count"]),
                    ranking_digest=existing["ranking_digest"],
                    created_at_ms=int(existing["created_at_ms"]),
                )
            self._conn.execute(
                """INSERT INTO rule_trial_runs
                   (trial_id, batch_id, rule_id, revision, payload_digest, total_samples,
                    qualified_count, rejected_count, ranking_digest, created_at_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trial_id, batch_id, record.rule_id, record.revision, payload_digest,
                    int(total_samples), int(qualified_count), int(rejected_count),
                    ranking_digest, now_ms,
                ),
            )
            self._conn.execute("COMMIT;")
            return TrialRunRecord(
                trial_id=trial_id,
                batch_id=batch_id,
                rule_id=record.rule_id,
                revision=record.revision,
                payload_digest=payload_digest,
                total_samples=int(total_samples),
                qualified_count=int(qualified_count),
                rejected_count=int(rejected_count),
                ranking_digest=ranking_digest,
                created_at_ms=now_ms,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def list_trials(
        self,
        rule_id: str | None = None,
        batch_id: str | None = None,
        revision: int | None = None,
    ) -> list[TrialRunRecord]:
        sql = "SELECT * FROM rule_trial_runs WHERE 1 = 1"
        params: list[Any] = []
        if rule_id is not None:
            sql += " AND rule_id = ?"
            params.append(rule_id)
        if batch_id is not None:
            sql += " AND batch_id = ?"
            params.append(batch_id)
        if revision is not None:
            sql += " AND revision = ?"
            params.append(revision)
        sql += " ORDER BY created_at_ms, trial_id"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            TrialRunRecord(
                trial_id=r["trial_id"],
                batch_id=r["batch_id"],
                rule_id=r["rule_id"],
                revision=int(r["revision"]),
                payload_digest=r["payload_digest"],
                total_samples=int(r["total_samples"]),
                qualified_count=int(r["qualified_count"]),
                rejected_count=int(r["rejected_count"]),
                ranking_digest=r["ranking_digest"],
                created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        ]

    def count_distinct_trial_batches(self, rule_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(DISTINCT batch_id) AS d FROM rule_trial_runs WHERE rule_id = ?",
            (rule_id,),
        ).fetchone()
        return int(row["d"])
