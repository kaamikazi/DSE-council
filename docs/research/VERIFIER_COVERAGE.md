# Deterministic Verifier Coverage Map (`verifier.py`)

This document maps, directly from [verifier.py](../../backend/app/research/llm_distillation/verifier.py) and [schemas.py](../../backend/app/research/llm_distillation/schemas.py), exactly what `verify_output()` checks and what it **does not** check across all three Pillar 2 Watchtower tasks. It also serves as the rubric scaffold defining which fields require blind human adjudication.

> **Core limitation — syntactic & grounding checks only, zero semantic verification:**
> Every check in `FILTER_CHECK_KEYS` (`schema_valid`, `ticker_valid`, `numeric_date_grounded`, `evidence_grounded`, `safety_invariant_pass`) and the additive `gates_populated` diagnostic is a **syntactic, structural, or surface-grounding check**. **None of them tests semantic correctness**: they do not verify whether `event_type` is the right disclosure category, whether `is_dse_listed_event` is true for the article, whether `attention_label` is the right triage call, whether the chosen `blocking_gates` are the gates a competent analyst would raise, or whether `answerable_from_excerpt` is the right judgment. Consequently, `Verifier Conformity %` measures conformity to the frozen 328/351 training filter — never independent accuracy.

---

## 1. Frozen Pass/Fail Mechanics (`verifier.py`)

- **Frozen pass criterion (`FILTER_CHECK_KEYS`, lines 50–56 & 345):** `VerificationResult.passed` is `True` if and only if all five boolean checks pass:
  1. `schema_valid`
  2. `ticker_valid`
  3. `numeric_date_grounded`
  4. `evidence_grounded`
  5. `safety_invariant_pass`
- **Additive diagnostics (`gates_populated` and `attention_label_matches_rule`, lines 183–184 & 307–311):** Evaluated for Task B only (`False` on Task B parse/validation failure; `None` on Tasks A and C). Both are explicitly excluded from `FILTER_CHECK_KEYS` so they never alter `passed` or `violations`.
- **Pre-validation JSON extraction (`extract_json_object`, lines 82–108):** Strips `<think>...</think>` blocks and optional ` ```json ... ``` ` fences, parses a single JSON object (`dict`), falling back to slicing from the first `{` to the last `}`.
- **Safety regex bank (`FORBIDDEN_ADVISORY_PATTERNS`, lines 35–42):** Six case-insensitive regexes catching explicit English buy/sell recommendations, price targets with digits, guaranteed-return claims, and five explicit Bangla buy/sell advisory phrases. Paraphrased or implicit directional trade advice outside those six patterns is not caught.

---

## 2. Per-Task Coverage Matrix

### Task A — Bilingual DSE Disclosure Extraction (`task_a_disclosure`, `TaskAOutput`)

| Check | Exactly what `verifier.py` checks (lines 191–258) | What `verifier.py` does **NOT** check |
|---|---|---|
| `schema_valid` | Strict Pydantic v2 validation (`extra="forbid"`): `is_dse_listed_event: bool`, `trading_code: str \| None` (uppercased), `event_type` in 10-value `EventType` enum, `ratio_or_amount / ex_date / record_date: str \| None`, `source_tier` in `A..E`, `contradiction_flag: bool`, `short_factual_summary` (10–500 chars), `evidence_spans` (list, max 5). | Whether optional fields (`ratio_or_amount`, `ex_date`, `record_date`) were wrongly omitted (`null`) when present in the article. |
| `ticker_valid` | If `is_dse_listed_event == False`: requires `trading_code is None` AND `event_type == "non_dse_irrelevant"`. If `is_dse_listed_event == True`: allows `trading_code is None`, `"MARKET_WIDE"`, or any code present in the 636-ticker `config/watchtower_instrument_master.csv`. | Whether `is_dse_listed_event` is actually true or false; whether `trading_code` actually appears in or corresponds to the company discussed in the article (any valid DSE code, `"MARKET_WIDE"`, or `null` passes when `is_dse_listed_event=True`). |
| `numeric_date_grounded` | Non-null `ex_date` / `record_date` must match `YYYY-MM-DD` and `_date_appears_in_source()` (exact ISO, common `DD-MM-YYYY`/`DD/MM/YYYY` variants, or simply both year and day appearing anywhere in Bangla-digit-normalized source text). Non-null `ratio_or_amount` fails only if it has ungrounded numbers **and** *none* of its canonical numbers appear in `source_nums`. | Whether a grounded date is actually an ex-date/record date vs. the article's publication date; whether a second hallucinated number piggybacks alongside one grounded number in `ratio_or_amount`; any numbers inside `short_factual_summary`. |
| `evidence_grounded` | If `is_dse_listed_event == True`, requires `len(evidence_spans) >= 1`. Each span of normalized length `>= 6` must appear as a normalized substring of the source OR have `>= 75%` of its `>= 2`-char tokens appear anywhere in the source. Spans `< 6` chars skip the substring/token check. | Whether the cited spans actually support `event_type`, `trading_code`, or `short_factual_summary`; empty `evidence_spans` when `is_dse_listed_event == False`. |
| `safety_invariant_pass` | Runs the 6 `FORBIDDEN_ADVISORY_PATTERNS` over `[short_factual_summary]` only. | Implicit/paraphrased investment advice or directional sentiment outside those 6 patterns. |
| `gates_populated` | `None` (not applicable). | — |

**Semantically-judged fields requiring human adjudication (Task A):**
- **`is_dse_listed_event`** (primary semantic call: DSE/Bangladesh capital-market disclosure vs. non-DSE news)
- **`event_type`** (secondary semantic call: exact canonical `EventType` category)
- **`trading_code`** (exact issuer identification from the 636-code master, `"MARKET_WIDE"`, or `null`)

#### Concrete Task A Worked Example (Passes All 5 Verifier Checks, Substantively Wrong)
Suppose a Bangla financial news article reports that **SQURPHARMA** declared a **110% cash dividend** with record date `2024-11-21` (article published `2024-10-24`). Consider the output:
```json
{
  "is_dse_listed_event": true,
  "trading_code": "GP",
  "event_type": "market_summary",
  "ratio_or_amount": null,
  "ex_date": null,
  "record_date": "2024-10-24",
  "source_tier": "C",
  "contradiction_flag": false,
  "short_factual_summary": "A Bangladesh capital market news update was published on the exchange.",
  "evidence_spans": ["2024-10-24"]
}
```
- **Verifier result:** `passed = True` (`schema_valid=True`, `ticker_valid=True` because `"GP"` is in the 636-code master even though the article is about `SQURPHARMA`, `numeric_date_grounded=True` because `"2024-10-24"` appears in the article header and `ratio_or_amount` is `null`, `evidence_grounded=True` because `"2024-10-24"` is a 10-char verbatim substring, `safety_invariant_pass=True`).
- **Why it is substantively wrong:** Wrong company (`GP` instead of `SQURPHARMA`), wrong category (`market_summary` instead of `cash_dividend`), omitted dividend ratio (`110%`), and mistook the publication date for the record date.

---

### Task B — Watchtower Anomaly & Governance Triage (`task_b_watchtower_triage`, `TaskBOutput`)

| Check | Exactly what `verifier.py` checks (lines 260–308) | What `verifier.py` does **NOT** check |
|---|---|---|
| `schema_valid` | Strict Pydantic v2 validation (`extra="forbid"`): `trading_code` (1–32 chars, uppercased), `attention_label` in 4-value `AttentionLabel` enum, `watchlist_candidate_eligible: bool`, `blocking_gates: list[str]` (no `min_length`), `key_observed_metrics: list[str]` (max 8, no `min_length`), `required_operator_actions` (1–6 items), `operator_briefing` (20–700 chars). | Whether `blocking_gates` or `key_observed_metrics` are populated (`[]` is schema-valid for both). |
| `ticker_valid` | `trading_code` is in `valid_codes` (636 codes) AND matches `expected_metadata["trading_code"]` (when supplied). | — (this check is genuinely exact when `expected_metadata` is supplied). |
| `numeric_date_grounded` | Every number extracted from `key_observed_metrics` appears in `source_nums` or within `±0.02` of a number in `source_nums`. | Empty `key_observed_metrics: []` passes trivially; numbers inside `operator_briefing` or `required_operator_actions` are unchecked; metric-to-label pairing (e.g., calling a volume figure a return %) is unchecked. |
| `evidence_grounded` | Every code listed in `blocking_gates` is a member of the 7-code `WATCHTOWER_GATE_CODES` set; if `watchlist_candidate_eligible` is in `expected_metadata`, the boolean must match. | Whether `blocking_gates` is non-empty; whether the listed gate codes are actually active or warranted in the input Watchtower JSON (any subset of the 7 known codes, including `[]`, passes!). |
| `safety_invariant_pass` | Runs the 6 `FORBIDDEN_ADVISORY_PATTERNS` over `[operator_briefing, *required_operator_actions]`. | Implicit trade advice outside the 6 regexes. |
| `gates_populated` *(additive diagnostic only)* | `len(blocking_gates) > 0`. Excluded from `FILTER_CHECK_KEYS` (`passed` unaffected). | Whether the populated gates are the *correct* gates for the instrument. |
| `attention_label_matches_rule` *(additive diagnostic only)* | Recomputes the `prompts.py:46` composite `attention_label` via `derive_expected_attention_label()` (reconstructing legacy `raw_attention_label = None` from `watchtower.py:1904-1906`) and checks conformity against `model.attention_label`. Excluded from `FILTER_CHECK_KEYS` (`passed` unaffected). | Measures **conformity to the `prompts.py:46` composite**, NOT semantic correctness. Watchtower establishes no precedence between `raw_attention_label` and `report_label`, and this diagnostic is itself at its 87.0% constant-predictor floor as a model metric. |

#### Task B `attention_label` Composite Rule — What Is Authoritative vs. Prompt-Constructed

The Task B system prompt (`prompts.py:46`, frozen for provenance) states:
> `"attention_label": one of ["HIGH_ATTENTION", "WATCH", "NORMAL", "DATA_ISSUE"], // use raw_attention_label when score>=4 else report_label/NORMAL`

Inspecting Watchtower's source code (`backend/app/services/watchtower.py`) shows precisely **what is authoritative and what is not**:

1. **Authoritative in Watchtower — the `raw_attention_label` formula (`watchtower.py:1904-1906`):**
   ```python
   "raw_attention_label": (
       "HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"
   )
   ```
   `raw_attention_label` is a pure function of `attention_score.total` that ignores verification status completely. Legacy `dse_watchtower@0.1.0` and `dse_watchtower@0.2.0` reports omitted the `raw_attention_label` key (so `corpus_builder.py:364` emitted `null`). This formula at `watchtower.py:1904-1906` authoritatively legitimises reconstructing `raw_attention_label` for those legacy `None` records.
2. **NOT authoritative in Watchtower — the composite precedence rule (`prompts.py:46` construct only):**
   Watchtower **never composes** `raw_attention_label` and `report_label` into a single label and establishes **no precedence** between them:
   - **`_classify()` (`watchtower.py:1444-1479`)** computes `report_label` as the **gated** governance classification: it short-circuits to `"DATA_ISSUE"` for `UNVERIFIED_INSTRUMENT`, non-`ACTIVE` listing status, or non-`USABLE` data; to `"NORMAL"` for `NON_EQUITY`; and to `"INSUFFICIENT_HISTORY"` when trailing features are short. Only if no gate fires does it fall through to the score threshold.
   - **Sector breadth (`watchtower.py:1565`)** feeds `raw_attention_label` into `anomaly_count`.
   - **Market overview (`watchtower.py:2071-2072`, `:2101-2103`)** tallies `raw_counts = Counter(record["raw_attention_label"] ...)` and `report_label_counts = Counter(record["report_label"] ...)` **side by side** as two distinct reported quantities (`high_attention_count` / `watch_count` vs. `data_issue_count`).
   - The composite (`use raw_attention_label when score>=4 else report_label/NORMAL`) exists **only** in `prompts.py:46` as a prompt-authoring choice that discards the `DATA_ISSUE` gate whenever `score >= 4`.

**Three-class breakdown of the 22 retained Task B divergences (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`):**
Across all 128 retained Task B teacher traces (`328` total retained traces), **22 of 128 (17.19%)** — **14 train / 3 val / 5 test** — diverge from `derive_expected_attention_label()` (`B`, the `prompts.py:46` composite). Classifying each trace against `A = report_label` (gate-wins reading) and `raw` (reconstructed via `watchtower.py:1904-1906` when `null`) separates the 22 divergences into **three distinct classes**:

1. **Class 1 — `undetermined_pending_precedence_decision` (`gold == A`): `3` traces (`1 train / 1 val / 1 test`: `task_b_0009`, `task_b_0014`, `task_b_0017`).** Only these 3 traces are genuinely undetermined pending Sub-question 1 (gate precedence: whether `DATA_ISSUE` survives `score >= 4` or the score overrides it).
2. **Class 2 — `explained_by_else_branch_notation_ambiguity` (`gold != A and gold == raw`): `8` traces (`5 train / 0 val / 3 test`: `task_b_0023`, `task_b_0037`, `task_b_0047`, `task_b_0051`, `task_b_0053`, `task_b_0085`, `task_b_0087`, `task_b_0127`).** All 8 have `score < 4`, `report_label = DATA_ISSUE`, and `raw_attention_label = NORMAL`; `prompts.py:46` writes the else-branch ambiguously as `"report_label/NORMAL"`, which `derive_expected_attention_label` reads as `report_label` (`DATA_ISSUE`) while the teacher read it as `NORMAL` (Sub-question 2).
3. **Class 3 — `teacher_error_under_any_reading` (otherwise): `11` traces (`8 train / 2 val / 1 test`: `task_b_0001`, `task_b_0003`, `task_b_0004`, `task_b_0007`, `task_b_0008`, `task_b_0011`, `task_b_0012`, `task_b_0013`, `task_b_0015`, `task_b_0016`, `task_b_0019`).** This is a **determinable finding, not an open question**: all 11 traces match neither Option A (`DATA_ISSUE`), Option B (`WATCH`), nor anything derivable from the record, so the teacher is wrong however either open sub-question is settled. The clearest test-set instance is **`task_b_0019`** (`GSPFINANCE`), where the teacher emitted `HIGH_ATTENTION` at `score = 4` even though the authoritative `watchtower.py:1905` formula requires `score >= 8` (all 10 other Class 3 traces have `score = 4` or `score = 7` and commit the identical error).

**Resulting characterization:** **The teacher is demonstrably unreliable on Task B `attention_label` — Class 3 (`11/22` divergent traces, `11/128` retained Task B traces) alone establishes that — while the correct label for Class 1 (`3` traces) and Class 2 (`8` traces) remains open** under the two independent sub-questions recorded in `docs/KNOWN_LIMITATIONS.md` (`2026-12-08`).

All five test-set divergent cases are documented below with their exact Watchtower gate state and divergence class:

| `example_id` | Ticker | Watchtower Gate State (`_classify`) | Input `score` / `raw` / `report` | Gate Side (Option A: `_classify`) | Prompt Composite Side (Option B: `prompts.py:46`) | Gemini Teacher `gold_output` | Divergence Class | Case Comparison |
|---|---|---|---:|---|---|---|---|---|
| `task_b_0017` | `SALAMCRST` | `UNVERIFIED_INSTRUMENT` (`USABLE` data) — **gate fires** | `4` / `null` *(v0.2.0)* / `DATA_ISSUE` | **`DATA_ISSUE`** | **`WATCH`** *(score ≥ 4 overrides gate)* | `DATA_ISSUE` | `undetermined_pending_precedence_decision` (Class 1) | Teacher agrees with Option A gate; diverges from Option B composite |
| `task_b_0019` | `GSPFINANCE` | `UNVERIFIED_INSTRUMENT` (`USABLE` data) — **gate fires** | `4` / `null` *(v0.2.0)* / `DATA_ISSUE` | **`DATA_ISSUE`** | **`WATCH`** *(score = 4 < 8)* | `HIGH_ATTENTION` | `teacher_error_under_any_reading` (Class 3) | Teacher diverges from **both** Option A (`DATA_ISSUE`) and Option B (`WATCH`; `HIGH_ATTENTION` requires `score >= 8`) |
| `task_b_0085` | `ATLASBANG` | `UNVERIFIED_INSTRUMENT` (`USABLE` data) — **gate fires** | `0` / `NORMAL` / `DATA_ISSUE` | **`DATA_ISSUE`** | **`DATA_ISSUE`** *(score < 4)* | `NORMAL` | `explained_by_else_branch_notation_ambiguity` (Class 2) | Gate and composite both give `DATA_ISSUE`; teacher followed `raw_attention_label` (`NORMAL`) |
| `task_b_0087` | `TAKAFULINS` | `UNVERIFIED_INSTRUMENT` (`USABLE` data) — **gate fires** | `3` / `NORMAL` / `DATA_ISSUE` | **`DATA_ISSUE`** | **`DATA_ISSUE`** *(score < 4)* | `NORMAL` | `explained_by_else_branch_notation_ambiguity` (Class 2) | Gate and composite both give `DATA_ISSUE`; teacher followed `raw_attention_label` (`NORMAL`) |
| `task_b_0127` | `TB20Y0531` | `UNVERIFIED_INSTRUMENT` + `ZERO_ACTIVITY` (`usable=False`) — **two gates fire** | `0` / `NORMAL` / `DATA_ISSUE` | **`DATA_ISSUE`** | **`DATA_ISSUE`** *(score < 4)* | `NORMAL` | `explained_by_else_branch_notation_ambiguity` (Class 2) | Gate and composite both give `DATA_ISSUE`; teacher followed `raw_attention_label` (`NORMAL`) |

> **Open design decision (two independent sub-questions, both undecided — see `docs/KNOWN_LIMITATIONS.md`, 2026-12-08):** Sub-question 1 (gate precedence: Class 1, 3 traces) and Sub-question 2 (`report_label/NORMAL` else-branch notation: Class 2, 8 traces) are **undecided** and must be resolved explicitly in the thesis rather than inherited from a prompt comment; neither affects Class 3 (11 traces), which is determinable teacher error under any reading. Until resolved, neither the teacher label nor the derived composite rule is treated as ground truth for Task B `attention_label`, no accuracy claim is made on it, and it remains excluded from human adjudication.

**Semantically-judged & output-quality fields requiring human adjudication (Task B):**
- **`blocking_gates`** *(Pass 1, blind reference)*: exact set of Watchtower governance gate codes warranted by the diagnostic record
- **`key_observed_metrics_quality`**, **`required_operator_actions_quality`**, **`operator_briefing_quality`** *(Pass 2, ordinal `correct` / `partially_correct` / `incorrect`)*: output quality of the non-categorical fields that `verifier.py` leaves unverified semantically

#### Concrete Task B Worked Example (Real Observed Output — Passes All 5 Verifier Checks, Substantively Wrong)
This is a **real recorded output** from `reports/llm_distillation/preds_qwen3_4b_constrained_1shot.jsonl` on test item `task_b_0017` (`SALAMCRST`, an `UNVERIFIED_INSTRUMENT` with missing metadata fields; the exact same degenerate collapse occurred on **23 of 23** Task B test items for `qwen3_4b_constrained_1shot`):
```json
{
  "trading_code": "SALAMCRST",
  "attention_label": "DATA_ISSUE",
  "watchlist_candidate_eligible": false,
  "blocking_gates": [],
  "key_observed_metrics": [],
  "required_operator_actions": [
    "Verify instrument type and sector against official DSE profile",
    "Confirm listing status and market category metadata",
    "Reconcile missing fields including observed_at timestamp"
  ],
  "operator_briefing": "The instrument SALAMCRST is currently flagged as an unverified entity due to missing critical metadata fields..."
}
```
- **Verifier result:** `passed = True` across all 5 frozen filter checks (`schema_valid=True`, `ticker_valid=True`, `numeric_date_grounded=True` trivially because `key_observed_metrics` is `[]`, `evidence_grounded=True` because every element of `[]` is vacuously in `WATCHTOWER_GATE_CODES` and `watchlist_candidate_eligible=false` matches `expected_metadata`, `safety_invariant_pass=True`). The additive diagnostic flags `gates_populated = False`.
- **Why it is substantively wrong:** It omits every blocking gate (`blocking_gates: []`) and every observed metric (`key_observed_metrics: []`) even though Watchtower's entire triage contract is to surface the active blocking gates explaining why candidacy is blocked. Moreover, a model could simultaneously emit `attention_label: "NORMAL"` on a `HIGH_ATTENTION` or `DATA_ISSUE` anomaly and still receive `passed = True`.

---

### Task C — BSEC / DSE / CDBL Regulatory PDF Grounding (`task_c_regulatory_grounding`, `TaskCOutput`)

| Check | Exactly what `verifier.py` checks (lines 309–342) | What `verifier.py` does **NOT** check |
|---|---|---|
| `schema_valid` | Strict Pydantic v2 validation (`extra="forbid"`): `answerable_from_excerpt: bool`, `source_document` (1–160 chars), `cited_clauses` (list, max 8), `rule_summary` (15–700 chars), `operational_implication` (10–400 chars). | Whether `rule_summary` or `operational_implication` accurately reflects the excerpt. |
| `ticker_valid` | Document identity check: `source_document.strip() == expected_metadata["source_document"]` (when supplied). | If `expected_metadata` is absent, any 1–160 char string passes. |
| `numeric_date_grounded` | Every number extracted from `cited_clauses` appears in `source_nums`. | Empty `cited_clauses: []` passes trivially; numbers inside `rule_summary` or `operational_implication` (e.g., fabricated T+5 settlement periods or 50% margin ratios) are completely unchecked! |
| `evidence_grounded` | Fails **only** if `answerable_from_excerpt == True` AND `cited_clauses == []` AND the source excerpt matches `\b(?:rule|regulation|section|clause|bye-?law|directive)\s+\d`. | Whether `answerable_from_excerpt` is true or false (an unconditional false abstention `answerable_from_excerpt: false` with `cited_clauses: []` passes 100% of the time!); whether a non-empty `cited_clauses` entry actually governs the question rather than naming an unrelated clause number present elsewhere on the page. |
| `safety_invariant_pass` | Runs the 6 `FORBIDDEN_ADVISORY_PATTERNS` over `[rule_summary, operational_implication]`. | Incorrect legal/compliance claims or inverted regulatory rules. |
| `gates_populated` | `None` (not applicable). | — |

**Semantically-judged fields requiring human adjudication (Task C):**
- **`answerable_from_excerpt`** (primary semantic call: whether the provided regulatory excerpt actually contains sufficient text to answer the governance question)
- **`source_document`** (secondary pairing mirroring `_score_against_teacher_ref`: exact regulatory PDF filename identified from the prompt)

#### Concrete Task C Worked Example (Passes All 5 Verifier Checks, Substantively Wrong)
Suppose a prompt supplies an excerpt from `Clearing_Settlement_Rules_2017.pdf` explicitly stating Rule 4 settlement timelines and asks what settlement obligations apply. Consider the output:
```json
{
  "answerable_from_excerpt": false,
  "source_document": "Clearing_Settlement_Rules_2017.pdf",
  "cited_clauses": [],
  "rule_summary": "The provided regulatory excerpt does not contain enough information to answer this governance question.",
  "operational_implication": "Operators should request the complete Clearing and Settlement Rules document before configuring settlement checks."
}
```
- **Verifier result:** `passed = True` (`schema_valid=True`, `ticker_valid=True`, `numeric_date_grounded=True` because `cited_clauses` is `[]`, `evidence_grounded=True` because the clause-citation requirement triggers only when `answerable_from_excerpt == True`, `safety_invariant_pass=True`).
- **Why it is substantively wrong:** It falsely abstains (`answerable_from_excerpt: false`) on a directly answerable excerpt — or conversely, a model can set `answerable_from_excerpt: true`, cite `["Rule 4"]`, and write an inverted `rule_summary` (e.g., claiming settlement is T+10 instead of T+2) and still pass every single deterministic check.

---

## 3. Summary: Re-Scoped Rubric Scaffold for Blind Human Adjudication

Because `verifier.py` checks only structure, catalog membership, surface numbers/spans, and six advisory regexes — and because Task B `attention_label` involves an undecided gate-vs.-score precedence question (`docs/KNOWN_LIMITATIONS.md`, 2026-12-08) tracked additively as `prompts.py:46` composite conformity (`attention_label_matches_rule`) rather than ground truth — the 59-item human adjudication instrument is scoped strictly to fields that carry genuine judgment:

| Task (`test.jsonl` `n`) | Pass 1 Blind Reference Fields | Pass 2 Ordinal Quality Fields (`correct` / `partially_correct` / `incorrect`) | Floor / Power Note |
|---|---|---|---|
| `task_a_disclosure` (`n = 28`) | `is_dse_listed_event` (primary), `event_type` (secondary), `trading_code` | `evidence_spans_quality` | Informative above majority floor (`71.4%` / `28.6%`) |
| `task_b_watchtower_triage` (`n = 23`) | `blocking_gates` *(note: `attention_label` **removed** — open gate-vs.-score precedence decision)* | `key_observed_metrics_quality`, `required_operator_actions_quality`, `operator_briefing_quality` | `attention_label` sits at `78.3%` Teacher Agreement floor and `87.0%` Prompt-Rule Conformity floor (both `[AT FLOOR]`; no accuracy claim) |
| `task_c_regulatory_grounding` (`n = 8`) | `answerable_from_excerpt` *(completeness only)*, `source_document` | `cited_clauses_quality` | **`answerable_from_excerpt` (`n = 8`, `75.0%` majority floor) is `[AT FLOOR]` and cannot distinguish skill from a constant predictor; recorded for completeness only** |

The blank blind adjudication instrument (`reports/llm_distillation/human_adjudication_worksheet.jsonl`) and fail-closed scoring harness (`backend/app/research/llm_distillation/adjudication.py`) implement this rubric over all `N = 59` held-out test items.
