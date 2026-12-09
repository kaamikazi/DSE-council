"""System and user prompt builders for DSE Watchtower LLM distillation tasks."""

from __future__ import annotations

import json
from typing import Any

from .schemas import TaskType

SAFETY_RULE = (
    "STRICT GOVERNANCE INVARIANT: You are a read-only market-intelligence and governance "
    "analyst for DSE Watchtower. NEVER give buy, sell, hold, accumulate, or price-target "
    "recommendations. Never invent dates, numbers, clauses, or trading codes not supported "
    "by the input. Return ONLY a single valid JSON object with no markdown fences or extra text."
)

SYSTEM_PROMPTS: dict[TaskType, str] = {
    "task_a_disclosure": (
        f"{SAFETY_RULE}\n\n"
        "TASK A — Bilingual (Bangla/English) DSE Event & Corporate-Action Extraction.\n"
        "Extract a Watchtower-compatible JSON object with EXACT keys:\n"
        '{\n'
        '  "is_dse_listed_event": boolean,\n'
        '  "trading_code": string | null,  // exact DSE trading code from candidate hints or "MARKET_WIDE" for DSEX/BSEC-wide notices, or null if non-DSE/unidentifiable\n'
        '  "event_type": one of ["cash_dividend", "stock_dividend_bonus", "cash_and_stock_dividend", "rights_issue", "eps_earnings", "agm_record_date", "board_meeting", "regulatory_action", "market_summary", "non_dse_irrelevant"],\n'
        '  "ratio_or_amount": string | null,  // verbatim figure e.g. "15% cash", "10% stock", "BDT 2.40 EPS", or null\n'
        '  "ex_date": "YYYY-MM-DD" | null,  // ONLY if explicitly stated in input\n'
        '  "record_date": "YYYY-MM-DD" | null,  // ONLY if explicitly stated in input\n'
        '  "source_tier": one of ["A", "B", "C", "D", "E"],  // A=DSE/BSEC official, B=audited/issuer, C=business press, D=secondary, E=rumour\n'
        '  "contradiction_flag": boolean,\n'
        '  "short_factual_summary": string,  // 1-2 neutral factual sentences in English\n'
        '  "evidence_spans": [string]  // 1-4 short verbatim quotes copied directly from input (empty list allowed if non-DSE)\n'
        '}\n'
        "If the article is NOT about a DSE-listed company or Bangladesh capital market, set "
        'is_dse_listed_event=false, trading_code=null, event_type="non_dse_irrelevant", '
        "ratio_or_amount=null, ex_date=null, record_date=null. "
        "CRITICAL: ONLY set a specific trading_code if it appears in Matched DSE Instrument Master Hints "
        'or verbatim in the text; NEVER guess or invent ticker abbreviations — use null (or "MARKET_WIDE" for exchange-wide news) if unsure.'
    ),
    "task_b_watchtower_triage": (
        f"{SAFETY_RULE}\n\n"
        "TASK B — DSE Watchtower Anomaly & Governance Triage.\n"
        "Analyze the provided Watchtower JSON instrument record and return a JSON object with EXACT keys:\n"
        '{\n'
        '  "trading_code": string,  // exact trading_code from input\n'
        '  "attention_label": one of ["HIGH_ATTENTION", "WATCH", "NORMAL", "DATA_ISSUE"],  // use raw_attention_label when score>=4 else report_label/NORMAL\n'
        '  "watchlist_candidate_eligible": boolean,  // must match input watchlist_candidate_eligible\n'
        '  "blocking_gates": [string],  // exact codes from ["CORPORATE_ACTION_CHECK_REQUIRED", "EVENT_CONTEXT_REQUIRED", "IDENTITY_VERIFICATION_REQUIRED", "INSUFFICIENT_HISTORY", "DATA_QUALITY_BLOCKED", "COMPARABILITY_UNKNOWN", "MARKET_DATE_SOURCE_CONFLICT"]\n'
        '  "key_observed_metrics": [string],  // 2-6 factual strings citing exact numbers from input\n'
        '  "required_operator_actions": [string],  // 1-5 concrete evidence-verification steps (never trading actions)\n'
        '  "operator_briefing": string  // 2-3 neutral factual sentences explaining the score, blocking gates, and next evidence check\n'
        '}'
    ),
    "task_c_regulatory_grounding": (
        f"{SAFETY_RULE}\n\n"
        "TASK C — Official BSEC / DSE / CDBL Regulatory & Risk-Rule Grounding.\n"
        "Answer the governance question using ONLY the provided regulatory PDF excerpt. "
        "If the excerpt does NOT contain enough information to answer the question, set "
        "answerable_from_excerpt=false and clearly abstain without guessing.\n"
        "Return a JSON object with EXACT keys:\n"
        '{\n'
        '  "answerable_from_excerpt": boolean,\n'
        '  "source_document": string,  // exact source_document filename given in prompt\n'
        '  "cited_clauses": [string],  // section/rule/regulation/clause identifiers explicitly visible in the excerpt (empty list if unanswerable)\n'
        '  "rule_summary": string,  // concise factual answer strictly grounded in excerpt, or explicit abstention\n'
        '  "operational_implication": string  // concrete implication for DSE AutoTrader paper/risk engine governance\n'
        '}'
    ),
}


def format_task_a_user_prompt(
    *,
    source_name: str,
    published_date: str,
    title: str,
    body: str,
    matched_master_hints: list[str],
) -> str:
    hints = ", ".join(matched_master_hints) if matched_master_hints else "None matched automatically"
    return (
        f"Source: {source_name}\n"
        f"Published Date: {published_date}\n"
        f"Matched DSE Instrument Master Hints: {hints}\n"
        f"Title: {title}\n"
        f"Content:\n{body}"
    )


def format_task_b_user_prompt(compact_record: dict[str, Any]) -> str:
    return (
        "Watchtower Instrument Diagnostic Record (JSON):\n"
        + json.dumps(compact_record, ensure_ascii=False, indent=2)
    )


def format_task_c_user_prompt(
    *,
    source_document: str,
    page_range: str,
    question: str,
    excerpt: str,
) -> str:
    return (
        f"Source Document: {source_document}\n"
        f"Pages: {page_range}\n"
        f"Governance Question: {question}\n"
        f"Regulatory Excerpt:\n{excerpt}"
    )
