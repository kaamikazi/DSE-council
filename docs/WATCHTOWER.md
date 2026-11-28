# DSE Watchtower v0.4.0

Watchtower is a local-only market-intelligence research scanner. It asks which verified
DSE equities are behaving unusually, what time-valid local evidence exists, and what a
human should investigate. It cannot create orders, fills, transactions, positions,
allocations, expected returns, or recommendations.

## Small architecture and evidence boundary

`app.services.watchtower` owns the read-only evidence index, multi-file Day End history,
16-feature calculation, deterministic attention score, investigation queue, and exactly
three reports: JSON, CSV, and Markdown. `app.services.watchtower_instrument_master` owns
exact-code extraction from saved official listing/profile pages. `app.watchtower_cli` is
the only entrypoint. There is no Watchtower database, migration, network client, broker,
worker, crawler, or UI.

Operator-owned raw evidence can be placed under:

- `End of day`
- `Market evidence/instrument master`
- `Market evidence/profiles`
- `Market evidence/history`
- `Market evidence/events`

Only `End of day` is required. Missing directories are not fetched. Raw files are never
rewritten. The canonical JSON report embeds a deterministic evidence-vault index with the
portable path, SHA-256, byte size, detected dates/codes, provenance class, parser result,
validation status, conflicts, observation-time fields, and research usability. Filesystem
modification time is never represented as publication or receipt time.

Each Day End file is identified from content, not filename. Watchtower requires exactly one
populated, structurally valid table. A valid official multi-date container is canonicalized
with the same trusted helper used by forward ingestion, then isolated into complete,
deterministic date-scoped research slices. Logical slice hashes deduplicate equivalent raw
containers without rewriting either source. Different logical content for the same date
becomes `MARKET_DATE_SOURCE_CONFLICT`; every source is preserved and that date is excluded.

## Historical research is not forward evidence

A manually acquired older Day End page is `HISTORICAL_RESEARCH_EVIDENCE`. It may improve a
Watchtower baseline, but it is never inserted into the frozen strategy's genuine forward
evidence. Market date and acquisition/receipt time are different facts. When receipt time
is known, the operator should preserve it in an attested sidecar or evidence record; an
unknown receipt time remains null. Watchtower never derives it from file modification time.

To backfill, manually save an official DSE Day End HTML/CSV file beneath `Market
evidence/history`, retain the raw file unchanged, and rerun the CLI. Single-date sources
remain supported. Multi-date sources contribute only validated date slices to historical
research; they never establish that the forward agent possessed a slice on its market date.
Review the vault validation result and history coverage before relying on the new baseline.

## Identity verification

The master statuses remain `VERIFIED_EQUITY`, `UNVERIFIED_INSTRUMENT`, and `NON_EQUITY`.
Official company profiles are parsed only from explicit labeled fields and joined by exact
trading code. There are no fuzzy joins, name inference, sector guesses, or "looks like an
equity" rules. Conflicting exact evidence remains nonactionable.

The conservative gate is unchanged: verified ordinary equity requires explicit local
official company name, sector, equity type, market category, listing status, a timezone-
aware operator-attested observation time, and source reference. Current local evidence
does not justify removing any field from that gate. Profile-on-demand is limited to current
raw anomalies scoring at least 4; quiet unverified instruments create no immediate request.

## History and features

Universe size is dynamic. Per-code history records first/latest observation, source-present
count, temporary absence, and return after absence using only neutral labels
`FIRST_OBSERVED`, `NOT_SOURCE_PRESENT`, and `RETURNED_TO_SOURCE`. Watchtower never infers an
IPO, delisting, suspension, or transfer. It retains raw/unadjusted official observations,
does not forward-fill, synthesize bars, replace no-trade rows, or infer adjusted prices.

The 16 latest-session features are daily return, opening gap, intraday range, volume/trade-
count/traded-value multiples, robust return/volume z-scores, trailing realized volatility,
volatility expansion, 20- and 60-session high/low observations, source-presence frequency,
and traded-session frequency. Trailing calculations use at most 60 eligible prior usable
observations and exclude the current session. Multiples and robust statistics require 40
prior usable observations; 20-session observations require 20 and 60-session observations
require 60. Realized volatility is the population standard deviation of up to 60 prior raw
daily returns and requires 40. Median and MAD are used for robust baselines. If MAD is zero,
the robust z-score is zero only when the current value equals the median; otherwise it is
unavailable. No division yields infinity.

Every feature reports one readiness state: `READY`, `INSUFFICIENT_HISTORY`,
`DATA_QUALITY_BLOCKED`, or `COMPARABILITY_UNKNOWN`. Cross-session raw-price features remain
`COMPARABILITY_UNKNOWN` without sufficient local corporate-action evidence. A price gap
never proves an action. Official manual action records may preserve event/effective/ex/
record dates and source hash, but Watchtower creates no adjustment factor.

## Corporate-action comparability

`--corporate-action-calendar <recovery.json>` supplies a calendar built by
[corporate-action recovery](CORPORATE_ACTION_RECOVERY.md). It is **opt-in**: without it,
every cross-session comparison behaves exactly as in v0.3.x.

With one, each feature is resolved over exactly the window it reads — one session for the
daily return and opening gap, 20 or 60 for the high/low observations, the full trailing
window for the robust and volatility features — so a 20-session feature is not penalised
by an action 55 sessions ago.

| `calendar_status` | Meaning | Readiness |
| --- | --- | --- |
| `NO_ACTION_ON_RECORD` | Window covered, no suspected action inside it | `READY` |
| `ACTION_ON_RECORD` | Suspected action inside the window | `COMPARABILITY_UNKNOWN` |
| `OUTSIDE_CALENDAR_COVERAGE` | Window reaches past what the calendar covers | `COMPARABILITY_UNKNOWN` |
| `SYMBOL_NOT_IN_CALENDAR` | No trustworthy coverage for this code | `COMPARABILITY_UNKNOWN` |

Coverage is the binding constraint, and the report states it. A calendar recovered from an
archive ending 2026-01-22 cannot resolve a comparison made in August 2026: those sessions
return `OUTSIDE_CALENDAR_COVERAGE` and stay unknown, because an unrecorded action could sit
in the uncovered months. A symbol whose divergence was never explained carries no coverage
at all rather than being read as "nothing happened".

`raw_prices_adjusted` remains `false` in every branch. A calendar tells Watchtower whether a
comparison is safe; it never licenses Watchtower to adjust an official raw observation, and
every candidate it carries is `corporate_action_suspected` awaiting review.

## Frozen attention score

The score is visible observable-anomaly severity, not confidence, alpha, expected return,
or a trade score. Events never change it. Thresholds are predeclared and are not tuned to
profit:

| Component | 1 point | 2 points | 3 points |
| --- | ---: | ---: | ---: |
| absolute daily return | >=5% | >=7.5% | >=10% |
| absolute opening gap | >=3% | >=5% | — |
| intraday range | >=5% | >=8% | — |
| each activity multiple | >=2x | >=5x | >=10x |
| each absolute robust z-score | >=3 | >=4 | >=5 |
| volatility expansion | >=2x | >=3x | >=5x |
| 20-session high or low | yes | — | — |

Score 4–7 is `WATCH`; score 8+ is `HIGH_ATTENTION`. Only a verified active equity with
sufficient feature history is candidate-eligible. An unverified code keeps its raw score
but is metadata-blocked. No grid search, profit optimization, Sharpe optimization, or
hindsight threshold selection is permitted.

## Events and investigation queue

`config/watchtower_events.json` is a manual JSON array. Required fields are `trading_code`,
`event_type`, `event_time`, `publication_time`, `observed_at`, `source_tier`,
`source_reference`, `short_factual_summary`, and `contradiction_flag`. Optional fields are
`available_at` (which must equal the later of publication and observation), `source_sha256`,
`effective_date`, `ex_date`, and `record_date`. All datetimes require offsets.

Trust tiers are A (DSE/BSEC/issuer-filed), B (audited/issuer releases), C (established
business publications), D (secondary providers), and E (social/rumour). Context states are
`NO_EVENT_EVIDENCE`, `OFFICIAL_EVENT_PRESENT`, `NEWS_CONTEXT_PRESENT`,
`CONTRADICTORY_EVIDENCE`, and `RUMOUR_ONLY`. Context never implies causality. Tier E cannot
raise the statistical score or label.

The human investigation queue can request verified-anomaly review, identity verification,
event context, corporate-action checks, or source-conflict review. Every item states what is
available, what is missing, and any already-preserved local official reference. It is not a
trade queue and performs no fetch.

## Run and operator workflow

From `backend`:

```powershell
.\.venv\Scripts\python.exe -m app.watchtower_cli --refresh-instrument-master
```

Defaults are the local evidence roots above, `config/watchtower_instrument_master.csv`,
`config/watchtower_instrument_master.provenance.json`, `config/watchtower_events.json`, and
`reports/watchtower/v0.4.0/YYYY-MM-DD`. Existing artifacts are accepted only when byte-
identical; different same-date output is not overwritten.

The operational SQLite file is only hashed before and after. Track A's frozen strategy,
25-symbol data, forward evidence, paper account, orders, fills, transactions, and
qualification state are outside Watchtower. The fixed safety state is:

```text
TRADING_MODE=paper
LIVE_TRADING_ENABLED=false
BROKER_ADAPTER=disabled
```

No credentials, OTP, Fortune login, live account, live order, or real-money effect is used.
