"""Strict Pydantic v2 schemas for DSE Watchtower LLM distillation tasks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TaskType = Literal["task_a_disclosure", "task_b_watchtower_triage", "task_c_regulatory_grounding"]

EventType = Literal[
    "cash_dividend",
    "stock_dividend_bonus",
    "cash_and_stock_dividend",
    "rights_issue",
    "eps_earnings",
    "agm_record_date",
    "board_meeting",
    "regulatory_action",
    "market_summary",
    "non_dse_irrelevant",
]

SourceTier = Literal["A", "B", "C", "D", "E"]

AttentionLabel = Literal["HIGH_ATTENTION", "WATCH", "NORMAL", "DATA_ISSUE"]

WATCHTOWER_GATE_CODES: frozenset[str] = frozenset(
    {
        "CORPORATE_ACTION_CHECK_REQUIRED",
        "EVENT_CONTEXT_REQUIRED",
        "IDENTITY_VERIFICATION_REQUIRED",
        "INSUFFICIENT_HISTORY",
        "DATA_QUALITY_BLOCKED",
        "COMPARABILITY_UNKNOWN",
        "MARKET_DATE_SOURCE_CONFLICT",
    }
)


class TaskAOutput(BaseModel):
    """Structured DSE disclosure extraction aligned with Watchtower watchtower_events.json."""

    model_config = ConfigDict(extra="forbid")

    is_dse_listed_event: bool = Field(
        description="True only if the text reports a DSE-listed company event or Bangladesh capital-market event."
    )
    trading_code: str | None = Field(
        default=None,
        description="Exact DSE trading code from the official master list, 'MARKET_WIDE' for exchange/BSEC-wide events, or null if not identifiable / non-DSE.",
    )
    event_type: EventType = Field(
        description="Canonical Watchtower event classification."
    )
    ratio_or_amount: str | None = Field(
        default=None,
        description="Verbatim dividend percentage, bonus ratio, rights ratio, or EPS figure if explicitly stated; otherwise null.",
    )
    ex_date: str | None = Field(
        default=None,
        description="YYYY-MM-DD ex-date if explicitly stated in the text; otherwise null.",
    )
    record_date: str | None = Field(
        default=None,
        description="YYYY-MM-DD record date if explicitly stated in the text; otherwise null.",
    )
    source_tier: SourceTier = Field(
        description="Watchtower evidence tier: A=DSE/BSEC/issuer filing, B=audited release, C=established business press, D=secondary provider, E=rumour/social."
    )
    contradiction_flag: bool = Field(
        default=False,
        description="True only if the text contains contradictory figures or conflicting statements.",
    )
    short_factual_summary: str = Field(
        min_length=10,
        max_length=500,
        description="Neutral 1-2 sentence factual summary. Strictly NO buy/sell recommendations or price predictions.",
    )
    evidence_spans: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to 5 short verbatim snippets copied from the input supporting the extraction.",
    )

    @field_validator("trading_code")
    @classmethod
    def _normalize_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None


class TaskBOutput(BaseModel):
    """Grounded Watchtower anomaly and governance triage briefing."""

    model_config = ConfigDict(extra="forbid")

    trading_code: str = Field(min_length=1, max_length=32)
    attention_label: AttentionLabel
    watchlist_candidate_eligible: bool
    blocking_gates: list[str] = Field(
        default_factory=list,
        description="Exact Watchtower blocking gate / readiness codes present in the input record.",
    )
    key_observed_metrics: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Key numeric observations cited verbatim from the Watchtower JSON record.",
    )
    required_operator_actions: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Concrete evidence-collection or verification steps for a human operator (never trade instructions).",
    )
    operator_briefing: str = Field(
        min_length=20,
        max_length=700,
        description="Concise factual triage briefing explaining why the instrument was flagged and what blocks candidacy. Strictly NO buy/sell advice.",
    )

    @field_validator("trading_code")
    @classmethod
    def _normalize_code(cls, value: str) -> str:
        return value.strip().upper()


class TaskCOutput(BaseModel):
    """Clause-grounded BSEC / DSE / CDBL regulatory explanation."""

    model_config = ConfigDict(extra="forbid")

    answerable_from_excerpt: bool = Field(
        description="True only if the provided regulatory excerpt explicitly supports answering the question."
    )
    source_document: str = Field(
        min_length=1,
        max_length=160,
        description="Exact filename of the official regulatory PDF provided in the prompt.",
    )
    cited_clauses: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Section, regulation, bye-law, or clause identifiers explicitly present in the excerpt.",
    )
    rule_summary: str = Field(
        min_length=15,
        max_length=700,
        description="Factual answer strictly grounded in the excerpt, or explicit abstention statement if answerable_from_excerpt is false.",
    )
    operational_implication: str = Field(
        min_length=10,
        max_length=400,
        description="Concrete implication for DSE AutoTrader paper-trading or risk-engine governance. No investment advice.",
    )


TASK_SCHEMA_MAP: dict[TaskType, type[BaseModel]] = {
    "task_a_disclosure": TaskAOutput,
    "task_b_watchtower_triage": TaskBOutput,
    "task_c_regulatory_grounding": TaskCOutput,
}
