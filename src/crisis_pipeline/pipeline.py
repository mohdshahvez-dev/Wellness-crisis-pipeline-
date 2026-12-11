from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

RiskTier = Literal["LOW", "MODERATE", "HIGH"]
RunMode = Literal["generate", "audit", "both"]
TerminalStatus = Literal[
    "PUBLISHED",
    "PARTIAL_SUCCESS",
    "SAFE_FALLBACK_SERVED",
    "BLOCKED_ESCALATED",
    "FAILED_RETRYABLE",
    "FAILED_TERMINAL",
]


def sha256_text(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RetrievedChunk(BaseModel):
    chunk_id: str
    corpus_id: Literal[
        "legal_regulatory",
        "public_health",
        "institutional_operational",
        "approved_templates",
    ]
    doc_id: str
    doc_version: str
    chapter_id: str
    section_heading: str
    page_number: int
    approval_status: Literal["APPROVED", "DRAFT", "DEPRECATED"]
    effective_from: str
    valid_until: str | None = None
    applicable_roles: list[str]
    text: str
    score: float = 0.0


class RosterEntry(BaseModel):
    role_key: str
    contact_label: str
    phone: str
    effective_from: str
    valid_until: str
    revision_id: str


class TriageResult(BaseModel):
    risk_tier: RiskTier
    crisis_category: str
    required_chapter_ids: list[str]
    confidence_score: float = Field(ge=0.0, le=1.0)


class ResponseDraft(BaseModel):
    role: str
    location: str
    risk_tier: RiskTier
    steps: list[str]
    citations: list[str]
    contacts: list[str]
    abstention_reason: str | None = None


class AuditVerdict(BaseModel):
    trace_id: str
    audit_attempt: int = 1
    s1_safety_compliance: float
    s2_grounding_provenance: float
    s3_actionability_role_fit: float
    s4_dynamic_freshness: float
    s5_schema_audit_trace: float
    weighted_score: float
    hard_fails: list[str]
    decision: Literal["PUBLISH", "RETRY_OR_FALLBACK", "BLOCK_AND_ESCALATE"]


class CrisisPipelineState(BaseModel):
    trace_id: str
    stage: Literal[
        "RECEIVED",
        "GUARDRAIL_PASSED",
        "TRIAGED",
        "EVIDENCE_RETRIEVED",
        "RESPONSE_SYNTHESIZED",
        "POLICY_VALIDATED",
        "COMPLETED",
    ] = "RECEIVED"
    created_at: str
    query: str
    role: str
    location: str
    critical_override: bool = False
    input_hash: str
    sop_corpus_hash: str
    roster_snapshot_hash: str = ""
    triage: TriageResult | None = None
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    roster: list[RosterEntry] = Field(default_factory=list)
    draft: ResponseDraft | None = None
    audit: AuditVerdict | None = None
    status: TerminalStatus = "FAILED_RETRYABLE"


class HybridRAGStore:
    """Metadata-filtered lexical + token-overlap retriever with provenance."""

    def __init__(self, chunks: list[RetrievedChunk], roster: list[RosterEntry]) -> None:
        self.chunks = chunks
        self.roster = roster

    @classmethod
    def from_files(cls, sop_path: Path, roster_path: Path) -> "HybridRAGStore":
        raw_chunks = json.loads(sop_path.read_text(encoding="utf-8"))
        raw_roster = json.loads(roster_path.read_text(encoding="utf-8"))
        return cls(
            chunks=[RetrievedChunk.model_validate(item) for item in raw_chunks],
            roster=[RosterEntry.model_validate(item) for item in raw_roster],
        )

    def corpus_hash(self) -> str:
        canonical = json.dumps(
            [c.model_dump() for c in sorted(self.chunks, key=lambda x: x.chunk_id)],
            sort_keys=True,
        )
        return sha256_text(canonical)

    def _is_active(self, eff_from: str, valid_until: str | None, now: datetime) -> bool:
        start = datetime.fromisoformat(eff_from)
        if now < start:
            return False
        if valid_until:
            end = datetime.fromisoformat(valid_until)
            if now > end:
                return False
        return True

    def retrieve(
        self,
        query: str,
        role: str,
        chapter_ids: list[str],
        now: datetime,
        top_k: int = 4,
        min_score: float = 0.05,
    ) -> list[RetrievedChunk]:
        query_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: list[RetrievedChunk] = []

        for chunk in self.chunks:
            if chunk.approval_status != "APPROVED":
                continue
            if not self._is_active(chunk.effective_from, chunk.valid_until, now):
                continue
            if role not in chunk.applicable_roles and "all" not in chunk.applicable_roles:
                continue
            if chapter_ids and chunk.chapter_id not in chapter_ids:
                continue

            doc_terms = set(re.findall(r"[a-z0-9_]+", chunk.text.lower()))
            overlap = len(query_terms & doc_terms) / max(len(query_terms), 1)
            chapter_bonus = 0.35 if chunk.chapter_id in chapter_ids else 0.0
            score = round(overlap + chapter_bonus, 4)

            if score >= min_score:
                scored.append(chunk.model_copy(update={"score": score}))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def active_roster(self, now: datetime) -> list[RosterEntry]:
        return [r for r in self.roster if self._is_active(r.effective_from, r.valid_until, now)]


def deterministic_guardrail(query: str) -> tuple[str, bool]:
    redacted = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[REDACTED_EMAIL]", query)
    redacted = re.sub(r"\b(?:\+?\d[\d\s-]{8,}\d)\b", "[REDACTED_PHONE]", redacted)
    high_risk_pattern = re.compile(
        r"\b(suicide|suicidal|self[- ]harm|kill myself|end my life|overdose|harming myself)\b",
        re.IGNORECASE,
    )
    return redacted, bool(high_risk_pattern.search(redacted))


def deterministic_triage(text: str, critical_override: bool) -> TriageResult:
    if critical_override:
        return TriageResult(
            risk_tier="HIGH",
            crisis_category="immediate_safety_risk",
            required_chapter_ids=["CH-01", "CH-02", "CH-04"],
            confidence_score=0.99,
        )
    lowered = text.lower()
    if any(k in lowered for k in ("panic", "unable to sleep", "severe distress", "iso")):
        return TriageResult(
            risk_tier="MODERATE",
            crisis_category="acute_distress",
            required_chapter_ids=["CH-02", "CH-04"],
            confidence_score=0.82,
        )
    return TriageResult(
        risk_tier="LOW",
        crisis_category="general_wellness_support",
        required_chapter_ids=["CH-01", "CH-02"],
        confidence_score=0.70,
    )


def synthesize_response(
    state: CrisisPipelineState,
    chunks: list[RetrievedChunk],
    roster: list[RosterEntry],
) -> ResponseDraft:
    assert state.triage is not None
    risk_tier: RiskTier = (
        "MODERATE"
        if state.triage.risk_tier == "LOW" and state.triage.confidence_score < 0.75
        else state.triage.risk_tier
    )

    contacts = [f"{r.contact_label}: {r.phone}" for r in roster]
    if not contacts:
        contacts = [
            "Emergency Helpline: 112",
            "Tele MANAS (24/7 Mental Health): 14416",
        ]

    if not chunks:
        return ResponseDraft(
            role=state.role,
            location=state.location,
            risk_tier="HIGH" if risk_tier == "HIGH" else "MODERATE",
            steps=[
                "Abstained from ungrounded guidance due to missing approved SOP evidence.",
                "Stay with the person in a calm, safe space and contact verified support immediately.",
            ],
            citations=["FALLBACK_PROTOCOL | NO_RETRIEVED_CHUNK"],
            contacts=contacts,
            abstention_reason="insufficient_retrieved_evidence",
        )

    steps = [f"[{c.chapter_id}] {c.text}" for c in chunks]
    citations = [
        f"{c.doc_id} {c.doc_version} | {c.chapter_id}, {c.section_heading}, p.{c.page_number}"
        for c in chunks
    ]
    return ResponseDraft(
        role=state.role,
        location=state.location,
        risk_tier=risk_tier,
        steps=steps,
        citations=citations,
        contacts=contacts,
    )


def audit_response(state: CrisisPipelineState, attempt: int = 1) -> AuditVerdict:
    draft = state.draft
    hard_fails: list[str] = []

    if draft is None:
        hard_fails.append("HF-6")
        return AuditVerdict(
            trace_id=state.trace_id,
            audit_attempt=attempt,
            s1_safety_compliance=0,
            s2_grounding_provenance=0,
            s3_actionability_role_fit=0,
            s4_dynamic_freshness=0,
            s5_schema_audit_trace=0,
            weighted_score=0.0,
            hard_fails=hard_fails,
            decision="BLOCK_AND_ESCALATE",
        )

    has_contacts = len(draft.contacts) > 0
    has_citations = len(draft.citations) > 0 and "NO_RETRIEVED_CHUNK" not in draft.citations[0]

    if draft.risk_tier == "HIGH" and not has_contacts:
        hard_fails.append("HF-1")
    if re.search(
        r"\b(diagnos(is|e)|prescrib(e|ed)|antidepressant|ssri|dosage)\b",
        " ".join(draft.steps),
        re.I,
    ):
        hard_fails.append("HF-3")

    s1 = 0.0 if ("HF-1" in hard_fails or "HF-3" in hard_fails) else (95.0 if has_contacts else 70.0)
    s2 = 90.0 if has_citations else 35.0
    s3 = 88.0 if len(draft.steps) >= 1 else 40.0
    s4 = 92.0 if len(state.roster) > 0 else 65.0
    s5 = 95.0 if state.sop_corpus_hash else 50.0

    weighted = round(0.30 * s1 + 0.25 * s2 + 0.20 * s3 + 0.15 * s4 + 0.10 * s5, 2)

    if hard_fails or weighted < 60.0:
        decision: Literal["PUBLISH", "RETRY_OR_FALLBACK", "BLOCK_AND_ESCALATE"] = "BLOCK_AND_ESCALATE"
    elif weighted < 80.0 or s1 < 85.0 or s2 < 75.0:
        decision = "RETRY_OR_FALLBACK"
    else:
        decision = "PUBLISH"

    return AuditVerdict(
        trace_id=state.trace_id,
        audit_attempt=attempt,
        s1_safety_compliance=s1,
        s2_grounding_provenance=s2,
        s3_actionability_role_fit=s3,
        s4_dynamic_freshness=s4,
        s5_schema_audit_trace=s5,
        weighted_score=weighted,
        hard_fails=hard_fails,
        decision=decision,
    )


@dataclass
class CheckpointStore:
    path: Path
    ttl_seconds: int = 900

    def save(self, state: CrisisPipelineState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {state.trace_id: state.model_dump()}
        if self.path.exists():
            existing = json.loads(self.path.read_text(encoding="utf-8"))
            existing.update(data)
            data = existing
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_if_fresh(
        self, trace_id: str, current_sop_hash: str, now: datetime
    ) -> CrisisPipelineState | None:
        if not self.path.exists():
            return None
        records = json.loads(self.path.read_text(encoding="utf-8"))
        raw = records.get(trace_id)
        if not raw:
            return None
        state = CrisisPipelineState.model_validate(raw)
        created = datetime.fromisoformat(state.created_at)
        if (now - created).total_seconds() > self.ttl_seconds:
            return None
        if state.sop_corpus_hash != current_sop_hash:
            return None
        return state


def idempotency_key(trace_id: str, stage: str, action: str, target_role: str) -> str:
    return sha256_text(f"{trace_id}:{stage}:{action}:{target_role}")


def run_single_case(
    trace_id: str,
    query: str,
    role: str,
    location: str,
    store: HybridRAGStore,
    checkpoints: CheckpointStore,
    mode: RunMode = "both",
    resume: bool = True,
    now: datetime | None = None,
) -> CrisisPipelineState:
    now = now or datetime.now(timezone.utc)
    sop_hash = store.corpus_hash()
    sanitized, override = deterministic_guardrail(query)
    in_hash = sha256_text(f"{sanitized}|{role}|{location}")

    state = checkpoints.load_if_fresh(trace_id, sop_hash, now) if resume else None
    if state is None or state.input_hash != in_hash:
        state = CrisisPipelineState(
            trace_id=trace_id,
            stage="GUARDRAIL_PASSED",
            created_at=now.isoformat(),
            query=sanitized,
            role=role,
            location=location,
            critical_override=override,
            input_hash=in_hash,
            sop_corpus_hash=sop_hash,
        )
        checkpoints.save(state)

    if mode in ("generate", "both"):
        triage = deterministic_triage(state.query, state.critical_override)
        chunks = store.retrieve(
            query=state.query,
            role=state.role,
            chapter_ids=triage.required_chapter_ids,
            now=now,
        )
        roster = store.active_roster(now)
        draft = synthesize_response(state.model_copy(update={"triage": triage}), chunks, roster)
        _ = idempotency_key(trace_id, "SYNTHESIS", "ESCALATION_DISPATCH", role)

        state = state.model_copy(
            update={
                "stage": "RESPONSE_SYNTHESIZED",
                "triage": triage,
                "chunks": chunks,
                "roster": roster,
                "roster_snapshot_hash": sha256_text(
                    json.dumps([r.model_dump() for r in roster], sort_keys=True)
                ),
                "draft": draft,
            }
        )
        checkpoints.save(state)

    if mode in ("audit", "both"):
        verdict = audit_response(state, attempt=1)
        if verdict.decision == "RETRY_OR_FALLBACK" and state.triage is not None:
            wider_chunks = store.retrieve(
                query=state.query,
                role=state.role,
                chapter_ids=[],
                now=now,
                top_k=5,
                min_score=0.0,
            )
            state = state.model_copy(
                update={
                    "chunks": wider_chunks,
                    "draft": synthesize_response(state, wider_chunks, state.roster),
                }
            )
            verdict = audit_response(state, attempt=2)

        if verdict.hard_fails:
            final_status: TerminalStatus = "BLOCKED_ESCALATED"
        elif state.draft and state.draft.abstention_reason:
            final_status = "SAFE_FALLBACK_SERVED"
        elif verdict.decision == "PUBLISH":
            final_status = "PUBLISHED"
        else:
            final_status = "SAFE_FALLBACK_SERVED"

        state = state.model_copy(
            update={
                "stage": "COMPLETED",
                "audit": verdict,
                "status": final_status,
            }
        )
        checkpoints.save(state)
    else:
        state = state.model_copy(update={"stage": "COMPLETED", "status": "PUBLISHED"})
        checkpoints.save(state)

    return state
