# Bangladesh risk-free rate: what is sourced, what is not

Compiled 2026-11-30. Data: `data/reference/bangladesh_risk_free_rates.csv` (annual, mixed
series) and `data/reference/bangladesh_tbill_364d_monthly.csv` (**37 monthly 364-day T-bill
observations, June 2023 – June 2026, all verified from primary sources**).

**Purpose.** `historical_strategy_research.py` sets `RISK_FREE_ANNUAL_PERCENT = Decimal("8.00")`
with the comment that it is an unverified placeholder. Every Sharpe, Sortino and Calmar in this
repository depends on it. This document records what could and could not be sourced from
Bangladesh Bank, so the placeholder can be replaced or, failing that, defended.

**Nothing in the repository has been changed as a result of this.** The 8.00 placeholder is
still in place. See §6 for why that decision is yours, not mine.

---

## 1. The headline: the placeholder is wrong in both directions

| Year | Call money (BB) | **Deposit rate / FDR (WDI)** | 364-day T-bill (BB) |
|---|---|---|---|
| 2012 | 12.82% | 10.22% | — |
| 2013 | 7.78% | **11.72%** | — |
| 2014 | 7.14% | 9.80% | — |
| 2015 | 4.63% | 8.24% | — |
| 2016 | 3.67% | 6.20% | — |
| 2017 | 3.77% | 5.61% | — |
| 2018 | 3.67% | 6.66% | — |
| 2019 | 4.43% | 6.78% | — |
| 2020 | 4.01% | 6.07% | — |
| 2021 | **2.10%** | **5.04%** | ~1.2% (unverified) |
| 2022 | 4.65% | 5.56% | — |
| 2023 | 6.68% | 6.52% | **9.12%** (Jun–Dec) |
| 2024 | **9.24%** | 8.52% | **11.81%** |
| 2025 | — | 9.35% | **10.80%** |
| 2026 | — | — | **10.23%** (Jan–Jun) |

Means across 2013–2024: call money **5.15%**, deposit rate **7.23%**. The 364-day bill averaged
**10.72%** from June 2023 to June 2026.

### The placeholder is defensible as an average and wrong as a constant

**8.00% is close to the mean retail deposit rate over the backtest window (7.23%).** That is
worth saying plainly, because it means the existing figures are not grossly misstated on
average. But the deposit rate ranged from **5.04% to 11.72%** — a factor of 2.3 — and a single
constant cannot represent that.

The consequence is specific and testable. `README.md` reports the best strategy breaking even
at **7.13%**. Against the contemporaneous deposit rate:

| Verdict | Years |
|---|---|
| **Strategy ahead** | 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023 — **8 years** |
| **Deposit ahead** | 2013, 2014, 2015, 2024, 2025 — **5 years** |

So the honest answer to "did these strategies beat the risk-free alternative?" is **yes through
the 2016–2023 low-rate stretch, and no at both ends of the sample.** A flat 8% reports a
uniform "no" and hides the structure entirely.

**And for the Phase 1 holdout it is too low.** Across 2024-02 → 2026-01 — the untouched
evaluation window in `DSE_DISTILLATION_VALIDATION_PROTOCOL.md` — the 364-day bill averaged
**11.26%** and never fell below 9.55%. The best cross-sectional strategy in
`DSE_DISTILLATION_PHASE1_RESULTS.md` nets 1.27% at the control policy and 5.27% at the best of
six pre-declared turnover policies. Against a real contemporaneous risk-free rate the gap is
roughly twice what the 8% placeholder implies, in the exact period held out for evaluation.

**The sharpest consequence is for the Phase 1 holdout period.** Across 2024-02 → 2026-01 —
the untouched evaluation window in `DSE_DISTILLATION_VALIDATION_PROTOCOL.md` — the 364-day
bill averaged **11.26%** and never fell below 9.55%. The best cross-sectional strategy in
`DSE_DISTILLATION_PHASE1_RESULTS.md` nets 1.27% at the control policy and 5.27% at the best of
six pre-declared turnover policies. Against a real contemporaneous risk-free rate of 11.26%,
the gap is roughly twice what the 8% placeholder implies.

**This is not a rounding issue — it is era-dependent enough to change conclusions.**
`README.md` reports breakeven risk-free rates of 7.13%, 6.77%, 6.68%, 4.38% and 3.84% for the
five strategies. Against a time-varying rate, "did these beat risk-free?" has different answers
in different years: plausibly yes in the 2016–2021 low-rate stretch, clearly no from 2023
onward. A single flat number cannot express that, and the current 8% flatters nothing — it
makes every strategy look worse than it was early and better than it was late.

---

## 2. What is sourced, and how firmly

The CSV carries a `provenance` column with exactly two values. **Read it before citing any
row.**

- **`verified_directly`** — I opened the Bangladesh Bank page or parsed the Bangladesh Bank
  file myself and read the number out of it.
- **`from_search_summary_UNVERIFIED`** — the figure appeared in a web-search summary of a
  Bangladesh Bank release or a news report. I did **not** open the underlying page. These rows
  have no `source_url` because I cannot name a page I actually read. **Do not put these in a
  thesis without opening the primary source.**

| Series | Coverage | Provenance |
|---|---|---|
| **T-bill 364-day, monthly weighted average** | **June 2023 – June 2026, 37 consecutive months** | Verified directly from five MEI issues, cross-checked |
| Call money weighted average, annual | **2012–2024, complete** | Verified directly from the Bangladesh Bank workbook |
| T-bill 91 / 182 / 364-day cut-off | Single auction, 30 Nov 2026 | Verified directly from the auction page |
| BGTB 2-year standard-tenor yield | 18 Nov 2026 | Verified directly |
| Bank rate | Oct 2026 (4.00%) | Verified directly |
| Scheduled-bank deposit rate | Aug 2026, Oct 2025 | Verified directly |
| T-bill 364-day, 2021 | Single point, ~1.2% | **Unverified** (CEIC, quoted in a search summary) |

| **Deposit and lending rate, annual** | **2012–2025, complete** | `verified_directly_secondary_source` — World Bank WDI API |

The annual CSV now carries 53 rows under three provenance labels:

| Label | Meaning | Count |
|---|---|---|
| `verified_directly` | Read from a Bangladesh Bank page or file by me | 24 |
| `verified_directly_secondary_source` | Read from the World Bank WDI API by me. WDI derives these from IMF IFS, so Bangladesh Bank is the ultimate but not the immediate source | 28 |
| `from_search_summary_UNVERIFIED` | Appeared in a search summary; underlying page never opened | 1 |

### A definitional gap between the two deposit-rate sources

World Bank WDI puts the 2024 deposit rate at **8.52%**. Bangladesh Bank's own
*Scheduled Banks Weighted Average Interest Rate — Deposits* runs **6.1–6.4%** through 2025–26.
Both are "the deposit rate" and they differ by roughly two points.

The likely reason is definitional: WDI/IFS reports a representative term-deposit rate, while
Bangladesh Bank's figure is a weighted average across all deposit types, including
low-yielding savings and current accounts. For a thesis the WDI series is the better proxy for
*the alternative a saver actually chooses* — nobody holds a current account instead of
equities — but **say which one you used and why**, because the two give different answers.

### The monthly series, and how it was cross-checked

Five "Major Economic Indicators: Monthly Update" issues were parsed — 2023-12, 2024-06,
2024-12, 2025-06 and 2026-06. Each carries a table, *Monthly weighted average yields on bills,
bonds, BB policy rates and call money rate*, with about 13 monthly rows. Because the issues
overlap, most months are reported by two or three independent documents.

**Every overlapping month agrees to the stated precision.** June 2023 (7.90%) and June 2024
(12.00%) are each confirmed by three separate issues. There are **zero conflicts** across 37
months. That is the cross-validation, and it is the reason this series can be cited.

Two traps the cross-check caught, both worth knowing if anyone re-runs this:

1. **The column order changes between issues.** Some carry a 14-Day column before 91-Day,
   which moves 364-Day from the third numeric column to the fourth. Indexing by position
   silently returns the 182-day yield instead — which is wrong by only 10–20 basis points and
   therefore entirely plausible. The parser reads the index off each issue's own header.
2. **The cover format changes.** Older issues say `Monthly Update (June, 2024)`; the 2026 issue
   says `Volume 06/2026 June 2026`. Since the rows are anchored by walking backwards from the
   issue month, a missed cover means a whole issue is silently dropped.

The monthly rows are **not** reconstructed from the charts on the same pages. Those charts do
contain the numbers — 168 bare decimals on one page — but with no reliable month mapping, and a
mis-assembled series would look completely plausible while being wrong. Only the numeric table
was used.

### Primary source for the complete series

- **File:** `time_series_data1972-2024.xlsx`
- **URL:** `https://www.bb.org.bd/econdata/time_series_data1972-2024.xlsx`
- **Published by:** Bangladesh Bank Statistics Department, Open Data Initiative
- **Size:** 2,392,340 bytes · **Last-Modified:** 2025-02-09 · **Retrieved:** 2026-11-29
- **SHA-256:** `cb369e5cf394555ffe9a5520be9625a82d9eef88cb1881074e714e3a555ec707`
- **Table used:** XVIII, "Monthly Average Call Money Market Rates (Weighted Average)",
  percent per annum
- Parsed with a standard-library xlsx reader, not `openpyxl`, so the repository's controlled
  pandas-engine boundary (`KNOWN_LIMITATIONS.md`) is untouched. No new dependency was added.

---

## 3. What could not be sourced, and why

**The 364-day series runs back to June 2023 and no further.** 2013 – mid-2023 could not be
sourced. Five routes were tried; the fifth worked for the recent era:

1. **The 1972–2024 historical workbook** has no Treasury bill table. Its 46 tables include
   XIVA (government *bonds* — tenors 2, 5, 7, 10, 13, 15, 20 years; 248 records), XIVB (bank
   rate, post office savings), XV (bank-wise announced rates), XVIII (call money). No bills.
2. **`econdata/intrate`** has no T-bill column at all — only bank rate, call money and
   scheduled-bank averages. Its yearly view starts at 2017 and its deposit and lending columns
   are mostly blank.
3. **The Treasury Bill/Bond Auction page** publishes exactly the right number — 364-day
   cut-off yield per auction, in a clean 14-column table — but only for the current month. Its
   archive is driven by JavaScript; posting `date_picker=2024-06` or `2019-03` to the form
   returns current-month data unchanged, with or without a session cookie. The archive endpoint
   was not found.
4. **Per-auction press releases** carry historical 364-day yields, but at one page per auction
   that is roughly 500 pages for 2013–2026.

5. **The "Major Economic Indicators: Monthly Update" PDFs** — **this worked**, and produced the
   37-month series in §2. But only five issues exist at
   `https://www.bb.org.bd/pub/monthly/selectedecooind/YYYY_month.pdf`: 2023-12, 2024-06,
   2024-12, 2025-06 and 2026-06. Every earlier `YYYY_month.pdf` returns HTTP 200 with a
   246-byte stub rather than a PDF, so **the archive simply does not reach back past late
   2023** at that path. The older publication archive at `pub/monthly/econtrds/etmonYY.pdf`
   goes back only to December 2021, and it is the Economic Trends series — the same family as
   the workbook in §2, which has no bill table at all. (One Economic Trends issue, `etnov26.pdf`,
   was downloaded and checked to confirm that: its only mention of treasury bills is in the
   glossary.)

6. **IMF IFS API** — dead at both known endpoints. The legacy
   `dataservices.imf.org/REST/SDMX_JSON.svc/CompactData/IFS/M.BD.FITB_PA` returns an empty
   body, and `api.imf.org/external/sdmx/2.1/data/IFS/...` returns
   `404 No such dataflow found: Dataflow=all:IFS(latest)`. IFS has moved; reaching the
   Treasury-bill-rate series now needs the current data.imf.org portal or a subscription.
7. **World Bank WDI API** — **this worked**, and produced the complete 2012–2025 deposit and
   lending rate series above. It has no Treasury-bill indicator, so it fills the gap with the
   FDR proxy rather than with the bill itself.

So the **364-day bill before June 2023** remains unsourced. Closing it needs CEIC, the current
IMF data portal, your university library, or manual collection from the ~500 individual auction
press releases. Given that the deposit rate is now complete for the whole window and is
arguably the more relevant benchmark for a retail DSE investor, chasing the pre-2023 bill is
low value. `pypdf` was installed at its `requirements/runtime.in`
pin (6.10.0) to read the PDFs; it was already a declared runtime dependency and simply absent
from the virtualenv, so nothing new was added to the dependency set.

One further caveat worth knowing: the other candidate workbook,
`pub/monthly/econtrds/statisticaltable.xlsx` (Monthly Economic Trends, 926 KB), advertises
monthly updates but reports `Last-Modified: 2021-07-26`. It is **stale by five years** and
would miss the entire high-rate period. It was deliberately not used.

---

## 4. A discrepancy between two official Bangladesh Bank sources

The yearly view of `econdata/intrate` reports call money of **1.90% for 2024** and 1.79% for
2020, under a column headed "End of period". Table XVIII of the workbook reports an annual
**average** of **9.24% for 2024** and 4.01% for 2020.

Part of the gap is definitional — end-of-period against annual average. But 1.90% for 2024 is
hard to reconcile with anything: the same page's monthly table shows call money between 9.3%
and 10.1% through 2025–26, and the 2024 monthly figures in the workbook are of that order.
**The 2024 end-of-period figure on the HTML page looks like an error.** I have not resolved it,
and I am not going to guess which is right. If you cite either, cite the workbook, state that
it is an annual average, and note the discrepancy.

---

## 5. Which rate should a DSE thesis actually use?

Three candidates, and the choice is a judgement that belongs in the methodology chapter rather
than in a constant.

| Candidate | 2013–2024 level | Argument for | Argument against |
|---|---|---|---|
| **Call money** | 2.1–9.2%, mean 5.15% | Official, complete, genuinely short-term, time-varying | **Interbank.** A retail investor cannot earn it. Using it flatters every strategy, badly so in 2016–2021 |
| **364-day T-bill** | 7.90–12.01% over Jun 2023 – Jun 2026, mean 10.72% | The standard academic risk-free; `README.md` already names it; **now a verified monthly series for the recent era, including the whole Phase 1 holdout** | Starts only in June 2023, so it cannot cover a 2013-start backtest on its own |
| **Deposit rate / FDR** | **5.04–11.72%, complete 2012–2025, mean 7.23%** | **The actual alternative** available to the investor the thesis is about, and the only series covering the whole backtest window | Comes via World Bank WDI rather than Bangladesh Bank directly, and disagrees with BB's own weighted-average deposit rate by ~2 points on definition |

My reading: **use the deposit rate as the primary benchmark and keep
`breakeven_risk_free_percent` as the headline**, since it needs no assumption at all. The
sourced series then does the work:

> The five strategies break even at 3.84–7.13%. The retail deposit rate averaged 7.23% across
> 2013–2024 but ranged from 5.04% to 11.72%; the best strategy's 7.13% breakeven beat it in 8
> of 13 years, losing in 2013–2015 and again in 2024–2025. The interbank call-money rate
> averaged 5.15%. The 364-day Treasury bill averaged 10.72% from June 2023 to June 2026 and
> 11.26% across the 2024-02 → 2026-01 holdout window, never dipping below 9.55%.

That is sourced, it needs no single flat number, and it makes the era-dependence explicit
instead of hiding it inside an assumption — which is the substantive improvement over the
placeholder, more than any change in the average level.

---

## 6. Why `RISK_FREE_ANNUAL_PERCENT` was not changed

Changing it would alter every published Sharpe, Sortino and Calmar, and therefore the strategy
metrics payloads. `KNOWN_LIMITATIONS.md` treats re-freezing strategy code hashes as a
significant event requiring evidence that evaluation reporting changed and no strategy identity
was redefined. That is a decision about published research identity, so it is yours.

If you do decide to move to a time-varying rate, the mechanical change is small — the backtest
already reports the rate it used in every metrics payload — but three things follow:

1. Every Sharpe in `README.md` and `docs/STRATEGY_VALIDATION.md` must be regenerated and the
   old figures marked superseded.
2. The series needs a documented rule for sessions between annual observations (step function
   on calendar year is the simplest defensible choice; do not interpolate).
3. The `provenance` column must gate it: only `verified_directly` rows should feed a published
   number.
