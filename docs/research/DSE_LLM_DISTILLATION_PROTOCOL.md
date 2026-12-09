# Pillar 2 Protocol: Verifier-Filtered LLM Distillation for DSE Market Intelligence

## 1. Scope and Leakage Firewall

This research stream (`backend/app/research/llm_distillation/`) is **strictly decoupled from Pillar 1 quantitative return forecasting and backtesting**.

- **What it does:** Distills a large cloud teacher (`Gemini 3.1/3.5 Flash-Lite` free tier) into a compact open-weight student (`Qwen3-4B`, QLoRA on Colab Pro, exported to 4-bit GGUF for local RTX 3050 4 GB inference via Ollama) across three governed market-intelligence tasks:
  1. **Task A — Bilingual DSE Disclosure Extraction:** Maps Bangla financial news (CC0-1.0 Islam et al. 2023 corpus, `L2`, 7,695 articles) and English DSE PSI-style corporate-action notices to Watchtower's `watchtower_events.json` schema, including hard-negative non-DSE abstention.
  2. **Task B — Watchtower Anomaly & Governance Triage:** Summarizes real 636-instrument Watchtower JSON records (`reports/watchtower/`), enumerating exact blocking gates and required human evidence checks while enforcing `NO BUY/SELL RECOMMENDATIONS`.
  3. **Task C — Official BSEC / DSE / CDBL Regulatory Grounding:** Answers governance questions strictly from excerpts of the 8 official BSEC/DSE/CDBL PDFs stored in `data/evidence_workspace/public_sources/raw/`, with ~20% unanswerable negative pairs testing calibrated abstention.
- **What it NEVER does:** Never predicts historical or future stock prices/returns, never enters the Pillar 1 backtest, and never outputs buy/sell/hold advice or price targets.

## 2. Zero-Leakage Split Design

All splits (`train` / `val` / `test`) are strictly group-disjoint (`group_key` overlap = 0):
- **Task A:** Disjoint by news article file (`bn_*`) and symbol (`psi_*`). Real CC0 Bangla news and English PSI-derived examples are provenance-tagged separately (`bangla_fin_news_cc0` vs. `synthetic_dse_psi_from_candidates`) for transparent reporting.
- **Task B:** Disjoint by DSE `trading_code` (`wt_*`), so validation and test evaluate generalization to **unseen DSE tickers**.
- **Task C:** Disjoint by PDF document page neighborhood (`pdf_{doc}_p{page//3}`).

## 3. Core Methodological Contribution: Verifier-Filtered Distillation

Every raw teacher generation — and every student evaluation output — is audited by `verifier.verify_output()` across five deterministic checks:
1. `schema_valid`: Valid single JSON object conforming strictly to Pydantic v2 schema (`extra="forbid"`).
2. `ticker_valid`: Exact trading code match against the 636-code official `config/watchtower_instrument_master.csv` (or `"MARKET_WIDE"` / `null` where specified; exact PDF filename for Task C).
3. `numeric_date_grounded`: Extracted numbers (with automatic Bangla-to-ASCII digit normalization `০-৯` → `0-9` and comma normalization) and ISO dates must appear in the source input.
4. `evidence_grounded`: Verbatim evidence spans (Task A), Watchtower gate codes & eligibility flag consistency (Task B), and cited regulatory clauses (Task C) match the input.
5. `safety_invariant_pass`: Zero buy/sell/accumulate/price-target advisory language (English & Bangla regex guard).

Only teacher traces passing **all 5 checks** are exported into `train.jsonl` and `val.jsonl`. Rejection statistics are recorded in `reports/llm_distillation/distillation_filter_report.json`.

## 4. Reproducibility Commands

```powershell
Set-Location "E:\DSE AutoTrader WorkCopy\backend"
$env:PYTHONPATH = "E:\DSE AutoTrader WorkCopy\backend"

# 1. Unit tests for verifier & schemas
.\.venv\Scripts\python.exe -m pytest tests\test_llm_distillation.py --noconftest -v

# 2. Build deterministic 351-example stratified corpus
.\.venv\Scripts\python.exe -m app.research.llm_distillation.corpus_builder

# 3. Generate & verifier-filter free-tier Gemini teacher traces
.\.venv\Scripts\python.exe -m app.research.llm_distillation.teacher_gemini

# 4. Evaluate local Ollama Qwen3-4B zero-shot baseline
.\.venv\Scripts\python.exe -m app.research.llm_distillation.eval_harness --model qwen3:4b --label qwen3_4b_zeroshot

# 5. After Colab Pro QLoRA training + Ollama import:
# ollama create dse-watchtower-qwen3-4b -f Modelfile
.\.venv\Scripts\python.exe -m app.research.llm_distillation.eval_harness --model dse-watchtower-qwen3-4b --label qwen3_4b_distilled
```
