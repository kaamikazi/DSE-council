# Corporate-action recovery

`app.services.corporate_action_recovery` recovers a **candidate** corporate-action
calendar from evidence already held locally. It addresses the first two open problems in
the README — corporate-action adjusted history, and a calendar with coverage back to at
least 2013 — without any new data source, vendor, or network access.

## The mechanism

The Mendeley end-of-day archive ships an adjusted and an unadjusted close for the same
symbol and session. Their ratio is a cumulative adjustment factor. It is flat while
nothing happens, steps on the effective date of a corporate action by that action's
factor, and reaches 1.0 at the end of the series, because the most recent observations
need no adjustment.

So the steps are observable evidence that an action occurred, and each step's size is the
factor the provider applied. SQUREPHARMA recovers as a clean ladder — 1.30, 1.15, 1.125,
1.10, 1.075, 1.07, 1.07, 1.05 — which is what a sequence of declared bonus percentages
looks like from the price side.

## What this is not

The recovered calendar is **suspected**, in exactly the sense
[Corporate actions](CORPORATE_ACTIONS.md) already reserves for inferred events.

- **No action type is ever named.** A factor of 1.15 is consistent with a declared 15%
  bonus, a 15% stock dividend, and other events; two price series cannot separate them.
  Every row is emitted as `corporate_action_suspected`, and the report states
  `action_type_established: false`.
- **Nothing is verified or approved.** Rows carry `inferred=true`,
  `verification_status=pending` and `review_decision=review_required`. The module writes
  no database rows; promoting a candidate into `corporate_action_records` is a separate,
  human decision.
- **A step's date is an effective date only.** It is not an announcement, ex, or record
  date, and this evidence cannot establish those.
- **Source files are never rewritten.** The archive is opened read-only and its SHA-256
  is recorded on every emitted row.

## Classifications

Every session's step is labelled, and the rejected ones are kept in the report so a
reviewer can see what was discarded and why.

| Classification | Meaning | Candidate? |
| --- | --- | ---: |
| `DECLARED_RATIO_MATCH` | Step matches a ratio DSE declarations cluster on | yes |
| `UNMATCHED_RATIO_STEP` | Real step, no declared ratio within tolerance | yes |
| `RECIPROCAL_PAIR_ARTIFACT` | `f` then approximately `1/f` on adjacent sessions | no |
| `BELOW_NOISE_FLOOR` | Under 1%; provider rounding in the adjusted series | no |

A reciprocal pair is a one-session misalignment between the two series, not two opposite
actions on consecutive days. Both sides are artifacts. A non-match is an absence of
corroboration, not evidence against an action, which is why those steps stay candidates.

## Symbol statuses

| Status | Meaning |
| --- | --- |
| `CANDIDATES_RECOVERED` | Steps found at a plausible density |
| `NO_DIVERGENCE_OBSERVED` | Series agree, or every step was an artifact |
| `SERIES_TOO_SHORT` | Fewer than 100 overlapping sessions; fails closed |
| `EXCESSIVE_STEP_DENSITY` | Above `MAX_STEPS_PER_YEAR`; evidence kept, candidates suppressed |
| `ADJUSTED_SERIES_MISSING` | No adjusted member for the symbol |
| `UNADJUSTED_SERIES_MISSING` | No unadjusted member for the symbol |

`EXCESSIVE_STEP_DENSITY` matters. A listed company does not restructure its share capital
twenty times a year, so that pattern is an unexplained data defect, not a calendar. Those
symbols are reported in full and contribute nothing to the candidate set.

## Predeclared thresholds

Set from the structure of DSE declarations, not tuned against an outcome.

| Threshold | Value | Basis |
| --- | --- | --- |
| `NOISE_FLOOR` | 1% | Actions are declared in whole or half percentages |
| `RECIPROCAL_TOLERANCE` | 0.5% | Detects `f` against `1/f` across one session |
| `MAX_STEPS_PER_YEAR` | 2.0 | Above a plausible capital-structure event rate |
| `DECLARED_RATIO_TOLERANCE` | 0.4% | Snapping window around declared ratios |
| `MINIMUM_OVERLAPPING_SESSIONS` | 100 | Below this, density is not estimable |

## Running it

From `backend`:

```powershell
.\.venv\Scripts\python.exe -m app.corporate_action_recovery_cli
```

Useful options: `--archive` for a different end-of-day archive, `--symbol CODE`
(repeatable) to restrict recovery, `--output-dir`, and `--no-write` to print the summary
without writing artifacts.

Output defaults to `reports/corporate_actions/v0.1.0/`:

- `corporate_action_recovery.json` — every symbol, every step, including rejections
- `corporate_action_candidates.csv` — the candidate calendar, columns aligned to
  `corporate_action_records`

Runs are deterministic: the same archive produces byte-identical artifacts. An existing
artifact is accepted only when byte-identical; a differing same-path output raises rather
than overwriting.

## Feeding Watchtower

[Watchtower](WATCHTOWER.md) consumes the JSON report via
`--corporate-action-calendar`, and uses it to decide whether a cross-session raw-price
comparison is safe. It is opt-in; without it Watchtower's comparability behaviour is
unchanged.

Coverage governs the result. The calendar recovered from the 2012-10 → 2026-01 archive
cannot resolve comparisons in the August 2026 Day End evidence, because an unrecorded
action could sit in the intervening months. Those comparisons return
`OUTSIDE_CALENDAR_COVERAGE` and remain unknown. Extending coverage — a newer archive, or
Day End evidence saved from inside the covered window for historical research — is what
converts the calendar into resolved comparability.

## Limitations

- Candidates are only as correct as the provider's adjustment. An action the provider
  missed leaves no step, and this module cannot see it.
- An action whose factor is under the noise floor is indistinguishable from rounding here.
- Cash dividends that the provider did not adjust for produce no step at all.
- `UNMATCHED_RATIO_STEP` rows are the review queue, not a finding. Expect genuine actions
  at undeclared ratios, rights issues, and residual data defects mixed together.
- The declared-ratio list is a corroboration aid drawn from common DSE declarations; it is
  not an official schedule and a match does not verify an event.
- Nothing here establishes listing or delisting dates. Universe eligibility remains a
  separate problem.
