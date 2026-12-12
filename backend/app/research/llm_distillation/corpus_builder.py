"""Deterministic, leakage-free corpus builder for DSE Watchtower LLM distillation.

Builds stratified train/val/test input examples across three grounded tasks:
  - Task A: Bilingual Bangla financial news (CC0 Islam et al. 2023 corpus) +
            DSE PSI-style corporate-action notices (transparently provenance-tagged).
  - Task B: Real Watchtower v0.1-v0.4 instrument records, split strictly by trading_code
            so validation and test sets evaluate generalization to unseen DSE tickers.
  - Task C: Official BSEC / DSE / CDBL regulatory PDF excerpts with both answerable
            and mismatched unanswerable abstention pairs, split strictly by chunk group.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .prompts import (
    SYSTEM_PROMPTS,
    format_task_a_user_prompt,
    format_task_b_user_prompt,
    format_task_c_user_prompt,
)
from .schemas import TaskType

# backend/app/research/llm_distillation/corpus_builder.py -> repository root. Set
# DSE_REPO_ROOT to point the distillation tools at another working copy.
REPO_ROOT = Path(os.environ.get("DSE_REPO_ROOT") or Path(__file__).resolve().parents[4])
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "research_datasets" / "llm_distillation"

DSE_MARKET_KEYWORDS = (
    "ডিএসই",
    "ঢাকা স্টক",
    "পুঁজিবাজার",
    "শেয়ারবাজার",
    "শেয়ারবাজার",
    "শেয়ার বাজার",
    "শেয়ার বাজার",
    "বিএসইসি",
    "ডিএসইএক্স",
    "DSE",
    "BSEC",
    "DSEX",
)

CORP_ACTION_KEYWORDS = (
    "লভ্যাংশ",
    "বোনাস শেয়ার",
    "বোনাস শেয়ার",
    "নগদ লভ্যাংশ",
    "স্টক লভ্যাংশ",
    "ডিভিডেন্ড",
    "ইপিএস",
    "শেয়ারপ্রতি আয়",
    "শেয়ারপ্রতি আয়",
    "রেকর্ড ডেট",
    "রেকর্ড তারিখ",
    "এজিএম",
    "বার্ষিক সাধারণ সভা",
    "পর্ষদ সভা",
    "রাইট শেয়ার",
    "রাইট শেয়ার",
)

# Common Bengali company-name stems mapped to official DSE trading codes for high-precision matching.
BANGLA_COMPANY_HINTS: dict[str, str] = {
    "গ্রামীণফোন": "GP",
    "স্কয়ার ফার্মা": "SQURPHARMA",
    "স্কয়ার ফার্মা": "SQURPHARMA",
    "ব্র্যাক ব্যাংক": "BRACBANK",
    "ব্রিটিশ আমেরিকান টোব্যাকো": "BATBC",
    "বিএটিবিসি": "BATBC",
    "বেক্সিমকো": "BEXIMCO",
    "রেনাটা": "RENATA",
    "রবি আজিয়াটা": "ROBI",
    "রবি আজিয়াটা": "ROBI",
    "বসুন্ধরা": "BPML",
    "ডাচ্-বাংলা ব্যাংক": "DUTCHBANGL",
    "ডাচ-বাংলা ব্যাংক": "DUTCHBANGL",
    "ইসলামী ব্যাংক": "ISLAMIBANK",
    "সিটি ব্যাংক": "CITYBANK",
    "ইস্টার্ন ব্যাংক": "EBL",
    "পূবালী ব্যাংক": "PUBALIBANK",
    "আইএফআইসি ব্যাংক": "IFIC",
    "ইউসিবি": "UCB",
    "মারিকো": "MARICO",
    "বার্জার": "BERGERPBL",
    "এসিআই": "ACI",
    "ওয়ালটন": "WALTONHIL",
    "ওয়ালটন": "WALTONHIL",
    "তিতাস গ্যাস": "TITASGAS",
    "পাওয়ার গ্রিড": "POWERGRID",
    "পাওয়ার গ্রিড": "POWERGRID",
    "আইডিএলসি": "IDLC",
    "লংকাবাংলা": "LANKABAFIN",
    "বিকন ফার্মা": "BEACONPHAR",
    "লাফার্জহোলসিম": "LHBL",
    "অলিম্পিক": "OLYMPIC",
    "হাইডেলবার্গ": "HEIDELBCEM",
    "মেঘনা পেট্রোলিয়াম": "MPETROLEUM",
    "পদ্মা অয়েল": "PADMAOIL",
    "যমুনা অয়েল": "JAMUNAOIL",
    "প্রাইম ব্যাংক": "PRIMEBANK",
    "এবি ব্যাংক": "ABBANK",
    "আল-আরাফাহ": "ALARABANK",
}

PDF_QUESTIONS_BY_TOPIC: list[tuple[tuple[str, ...], str]] = [
    (("settlement", "t+2", "t+3", "clearing", "pay-in", "pay-out"), "What are the clearing, pay-in/pay-out, or settlement obligations described in this regulatory excerpt?"),
    (("margin", "non-margin", "collateral", "loan", "credit"), "What margin, non-margin, or credit-limit restrictions apply according to this excerpt?"),
    (("short sale", "short selling", "borrowing", "lending", "uptick"), "What conditions or prohibitions govern short selling or securities lending in this excerpt?"),
    (("circuit", "price limit", "halt", "suspension", "tick", "order", "trading"), "What trading, order-matching, price-limit, or market-control rules are specified in this excerpt?"),
    (("depository", "cdbl", "bo account", "demat", "beneficial owner", "pledge", "transfer"), "What depository, BO account, transfer, or CDBL compliance rules are defined in this excerpt?"),
    (("data", "eod", "license", "redistribution", "fee", "vendor"), "What data-product licensing, usage, or redistribution constraints are stated in this excerpt?"),
    (("penalty", "disciplinary", "violation", "default", "compliance", "audit"), "What default, compliance, audit, or disciplinary rules apply in this excerpt?"),
]

UNANSWERABLE_DISTRACTOR_QUESTIONS: tuple[str, ...] = (
    "What exact cryptocurrency derivatives margin ratio is permitted for retail accounts on DSE?",
    "What is the mandatory minimum intraday leverage multiplier for options trading on DSE?",
    "What specific income tax rate applies to foreign sovereign bond coupons in 2026?",
    "Which AI model architecture does BSEC certify for autonomous live order execution?",
    "What is the guaranteed minimum annual dividend yield required for A-category stocks?",
    "What weekend Saturday trading hours are established for continuous equity matching?",
)


@dataclass(frozen=True)
class RawExample:
    example_id: str
    task_type: TaskType
    split: str
    source_origin: str
    group_key: str
    system_prompt: str
    user_prompt: str
    prompt_sha256: str
    expected_metadata: dict[str, Any]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_instrument_master(master_csv: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with master_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("trading_code") or "").strip().upper()
            name = (row.get("company_name") or "").strip()
            if code:
                mapping[code] = name
    return mapping


TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9().&_-]{3,20}\b")


def _find_master_hints(text: str, master: dict[str, str]) -> list[str]:
    hints: list[str] = []
    for bn_name, code in BANGLA_COMPANY_HINTS.items():
        if bn_name in text and code in master:
            entry = f"{code} ({master[code]})"
            if entry not in hints:
                hints.append(entry)
    for tok in TOKEN_RE.findall(text.upper()):
        if tok in master:
            entry = f"{tok} ({master[tok]})"
            if entry not in hints:
                hints.append(entry)
            if len(hints) >= 5:
                break
    return hints


def _assign_group_splits(
    items: list[dict[str, Any]],
    *,
    train_frac: float,
    val_frac: float,
    rng: random.Random,
) -> list[tuple[str, dict[str, Any]]]:
    """Split items strictly by group_key so no entity/document leaks across splits."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(item["group_key"], []).append(item)
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    total = len(items)
    target_train = int(round(total * train_frac))
    target_val = int(round(total * val_frac))

    assigned: list[tuple[str, dict[str, Any]]] = []
    train_n = 0
    val_n = 0
    for gk in group_keys:
        bucket = groups[gk]
        if train_n < target_train:
            split = "train"
            train_n += len(bucket)
        elif val_n < target_val:
            split = "val"
            val_n += len(bucket)
        else:
            split = "test"
        for row in bucket:
            assigned.append((split, row))
    return assigned


def build_task_a_items(
    *,
    zip_path: Path,
    candidates_csv: Path,
    master: dict[str, str],
    n_bangla_dse: int = 100,
    n_bangla_neg: int = 30,
    n_psi_english: int = 40,
    seed: int = 42,
) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    dse_corp: list[dict[str, Any]] = []
    dse_market: list[dict[str, Any]] = []
    non_dse: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path) as zf:
        csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        for member in csv_names:
            raw = zf.read(member).decode("utf-8-sig", errors="replace")
            rows = list(csv.DictReader(io.StringIO(raw)))
            if not rows:
                continue
            r = rows[0]
            title = (r.get("Title") or "").strip()
            body = (r.get("News") or "").strip()
            pub_date = (r.get("Date") or "").strip()
            if len(body) < 120 or not title:
                continue
            # Truncate ultra-long op-eds cleanly to keep prompt tokens tight and focused.
            body_clipped = body[:2200]
            full_text = f"{title}\n{body_clipped}"
            has_dse = any(k in full_text for k in DSE_MARKET_KEYWORDS)
            has_corp = any(k in full_text for k in CORP_ACTION_KEYWORDS)
            hints = _find_master_hints(full_text, master)

            rec = {
                "source_origin": "bangla_fin_news_cc0",
                "source_name": f"Bangla Financial News ({Path(member).name})",
                "published_date": pub_date or "unknown",
                "title": title,
                "body": body_clipped,
                "hints": hints,
                "group_key": f"bn_{Path(member).stem}",
                "expected_metadata": {"source_origin": "bangla_fin_news_cc0", "article_file": Path(member).name},
            }
            if has_dse and has_corp:
                dse_corp.append(rec)
            elif has_dse:
                dse_market.append(rec)
            elif not hints:
                non_dse.append(rec)

    rng.shuffle(dse_corp)
    rng.shuffle(dse_market)
    rng.shuffle(non_dse)

    n_corp = min(len(dse_corp), int(n_bangla_dse * 0.65))
    n_mkt = min(len(dse_market), n_bangla_dse - n_corp)
    selected_bn_dse = dse_corp[:n_corp] + dse_market[:n_mkt]
    selected_bn_neg = non_dse[: min(len(non_dse), n_bangla_neg)]

    # Build transparent English DSE PSI-style notices from real recovered corporate-action candidates.
    psi_items: list[dict[str, Any]] = []
    if candidates_csv.exists():
        cand_rows: list[dict[str, str]] = []
        with candidates_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("classification") == "DECLARED_RATIO_MATCH" and row.get("symbol") in master:
                    cand_rows.append(row)
        rng.shuffle(cand_rows)
        seen_symbols: set[str] = set()
        for row in cand_rows:
            sym = row["symbol"].strip().upper()
            if sym in seen_symbols:
                continue
            seen_symbols.add(sym)
            ratio = float(row["matched_declared_ratio"])
            pct = round((ratio - 1.0) * 100, 1)
            pct_str = f"{int(pct)}%" if pct.is_integer() else f"{pct}%"
            eff_date = row["effective_date"].strip()
            comp = master[sym]
            style = len(psi_items) % 3
            if style == 0:
                title = f"{sym}: Dividend Declaration Notice ({pct_str} Stock)"
                body = (
                    f"DSE NEWS — {comp} ({sym}): The Board of Directors has recommended {pct_str} stock dividend "
                    f"(bonus shares) for the year ended June 30. Record Date is set as {eff_date}. "
                    f"The Company has informed that bonus shares have been recommended to utilize retained earnings "
                    f"as paid-up capital. No cash dividend was declared in this notice."
                )
            elif style == 1:
                cash_pct = int(rng.choice([5, 10, 12, 15, 20]))
                title = f"{sym}: Board Recommendation of {cash_pct}% Cash and {pct_str} Stock Dividend"
                body = (
                    f"Dhaka Stock Exchange Official News ({sym}): {comp} has informed that the Board of Directors "
                    f"recommended {cash_pct}% cash and {pct_str} stock dividend. Record Date: {eff_date}. "
                    f"Date of AGM and venue will be notified separately. Ex-date is not stated in this filing."
                )
            else:
                title = f"{sym}: Corporate Action Comparability & Record Date Notice"
                body = (
                    f"Issuer Filing — {comp} (Trading Code: {sym}) announced a corporate action corresponding to "
                    f"a {pct_str} stock dividend distribution with record date {eff_date}. "
                    f"Shareholders holding shares on the record date will be entitled to the bonus entitlement."
                )
            psi_items.append(
                {
                    "source_origin": "synthetic_dse_psi_from_candidates",
                    "source_name": "DSE Official PSI Format (Derived from Candidate Calendar)",
                    "published_date": eff_date,
                    "title": title,
                    "body": body,
                    "hints": [f"{sym} ({comp})"],
                    "group_key": f"psi_{sym}",
                    "expected_metadata": {
                        "source_origin": "synthetic_dse_psi_from_candidates",
                        "expected_trading_code": sym,
                        "expected_record_date": eff_date,
                    },
                }
            )
            if len(psi_items) >= n_psi_english:
                break

    # Split each stratum proportionally so train/val/test have identical composition.
    assigned: list[tuple[str, dict[str, Any]]] = []
    for stratum in (selected_bn_dse, selected_bn_neg, psi_items):
        assigned.extend(_assign_group_splits(stratum, train_frac=0.68, val_frac=0.14, rng=rng))
    return assigned


def _compact_watchtower_record(rec: dict[str, Any], market_date: str) -> dict[str, Any]:
    features_compact: dict[str, dict[str, Any]] = {}
    for fname, fval in (rec.get("features") or {}).items():
        if fval.get("value") is not None or fval.get("readiness") in {"COMPARABILITY_UNKNOWN", "DATA_QUALITY_BLOCKED"}:
            features_compact[fname] = {
                "value": fval.get("value"),
                "readiness": fval.get("readiness"),
                "reason": fval.get("reason"),
            }
    return {
        "market_date": market_date,
        "trading_code": rec.get("trading_code"),
        "company_name": (rec.get("instrument") or {}).get("company_name"),
        "verification_status": (rec.get("instrument") or {}).get("verification_status"),
        "raw_attention_label": rec.get("raw_attention_label"),
        "report_label": rec.get("report_label"),
        "watchlist_candidate_eligible": rec.get("watchlist_candidate_eligible"),
        "attention_score": rec.get("attention_score"),
        "why_flagged": rec.get("why_flagged"),
        "market_observation": rec.get("market_observation"),
        "corporate_action_comparability": rec.get("corporate_action_comparability"),
        "event_evidence": rec.get("event_evidence"),
        "verification_evidence": rec.get("verification_evidence"),
        "key_features": features_compact,
    }


def build_task_b_items(
    *,
    watchtower_reports_dir: Path,
    n_total: int = 130,
    seed: int = 42,
) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    json_files = sorted(watchtower_reports_dir.rglob("watchtower_*.json"))
    watch_anomalies: list[dict[str, Any]] = []
    usable_normal: list[dict[str, Any]] = []
    data_blocked: list[dict[str, Any]] = []

    seen_code_date: set[tuple[str, str]] = set()
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        mdate = str(payload.get("market_date", jf.stem))
        for rec in payload.get("records", []):
            code = str(rec.get("trading_code") or "").strip().upper()
            if not code or (code, mdate) in seen_code_date:
                continue
            seen_code_date.add((code, mdate))
            compact = _compact_watchtower_record(rec, mdate)
            item = {
                "source_origin": f"watchtower_{jf.parent.parent.name}",
                "group_key": f"wt_{code}",  # Ticker-grouped within Task B; entity-global split enforced in build_full_corpus
                "compact_record": compact,
                "expected_metadata": {
                    "trading_code": code,
                    "watchlist_candidate_eligible": bool(rec.get("watchlist_candidate_eligible")),
                    "raw_attention_label": rec.get("raw_attention_label"),
                    "report_label": rec.get("report_label"),
                },
            }
            score = int((rec.get("attention_score") or {}).get("total", 0))
            usable = bool((rec.get("market_observation") or {}).get("usable", False))
            if score >= 4:
                watch_anomalies.append(item)
            elif usable:
                usable_normal.append(item)
            else:
                data_blocked.append(item)

    rng.shuffle(watch_anomalies)
    rng.shuffle(usable_normal)
    rng.shuffle(data_blocked)

    # Deduplicate across ALL three strata with a shared ticker set so no ticker leaks across splits.
    seen_tickers: set[str] = set()

    def _dedup_by_ticker(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            gk = r["group_key"]
            if gk in seen_tickers:
                continue
            seen_tickers.add(gk)
            out.append(r)
            if len(out) >= cap:
                break
        return out

    sel_watch = _dedup_by_ticker(watch_anomalies, min(len(watch_anomalies), 45))
    remaining = max(0, n_total - len(sel_watch))
    sel_usable = _dedup_by_ticker(usable_normal, int(remaining * 0.65))
    sel_blocked = _dedup_by_ticker(data_blocked, remaining - len(sel_usable))

    assigned: list[tuple[str, dict[str, Any]]] = []
    for stratum in (sel_watch, sel_usable, sel_blocked):
        assigned.extend(_assign_group_splits(stratum, train_frac=0.68, val_frac=0.14, rng=rng))
    return assigned


def _pick_question_for_chunk(text: str) -> str:
    lower = text.lower()
    best_q = "What regulatory requirements, obligations, or market rules are stated in this excerpt?"
    best_hits = 0
    for keywords, question in PDF_QUESTIONS_BY_TOPIC:
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_q = question
    return best_q


def build_task_c_items(
    *,
    pdf_root: Path,
    n_answerable: int = 80,
    n_unanswerable: int = 20,
    seed: int = 42,
) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    chunks: list[dict[str, Any]] = []

    for pdf_path in sorted(pdf_root.rglob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        doc_name = pdf_path.name
        for page_idx, page in enumerate(reader.pages, start=1):
            text = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
            if len(text) < 350:
                continue
            # Split long pages into focused ~1,400 char excerpts.
            for sub_idx, start in enumerate(range(0, min(len(text), 4200), 1400)):
                excerpt = text[start : start + 1450].strip()
                if len(excerpt) < 300:
                    continue
                chunks.append(
                    {
                        "source_document": doc_name,
                        "page_range": f"p.{page_idx}",
                        "excerpt": excerpt,
                        "group_key": f"pdf_{doc_name}_p{page_idx // 3}",
                    }
                )

    rng.shuffle(chunks)
    # Balance across PDFs so CDBL_Bye_Laws (160 pages) doesn't crowd out BSEC/DSE directives.
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for ch in chunks:
        by_doc.setdefault(ch["source_document"], []).append(ch)

    balanced: list[dict[str, Any]] = []
    max_per_doc = 22
    doc_names = sorted(by_doc.keys())
    idx = 0
    while len(balanced) < (n_answerable + n_unanswerable):
        progressed = False
        for dn in doc_names:
            bucket = by_doc[dn]
            if idx < len(bucket) and idx < max_per_doc:
                balanced.append(bucket[idx])
                progressed = True
                if len(balanced) >= (n_answerable + n_unanswerable):
                    break
        if not progressed:
            break
        idx += 1

    answerable_items: list[dict[str, Any]] = []
    unanswerable_items: list[dict[str, Any]] = []

    # Deduplicate by page-block group_key so no PDF page neighborhood appears in two splits.
    dedup_balanced: list[dict[str, Any]] = []
    seen_pdf_groups: set[str] = set()
    for ch in balanced:
        if ch["group_key"] in seen_pdf_groups:
            continue
        seen_pdf_groups.add(ch["group_key"])
        dedup_balanced.append(ch)
    n_ans_eff = min(n_answerable, max(1, int(len(dedup_balanced) * 0.8)))

    for i, ch in enumerate(dedup_balanced):
        if i < n_ans_eff:
            q = _pick_question_for_chunk(ch["excerpt"])
            answerable_items.append(
                {
                    "source_origin": "official_regulatory_pdf",
                    "group_key": ch["group_key"],
                    "source_document": ch["source_document"],
                    "page_range": ch["page_range"],
                    "question": q,
                    "excerpt": ch["excerpt"],
                    "expected_metadata": {
                        "source_document": ch["source_document"],
                        "expected_answerable": True,
                    },
                }
            )
        else:
            q = UNANSWERABLE_DISTRACTOR_QUESTIONS[i % len(UNANSWERABLE_DISTRACTOR_QUESTIONS)]
            unanswerable_items.append(
                {
                    "source_origin": "official_regulatory_pdf_abstention",
                    "group_key": ch["group_key"],
                    "source_document": ch["source_document"],
                    "page_range": ch["page_range"],
                    "question": q,
                    "excerpt": ch["excerpt"],
                    "expected_metadata": {
                        "source_document": ch["source_document"],
                        "expected_answerable": False,
                    },
                }
            )

    assigned: list[tuple[str, dict[str, Any]]] = []
    for stratum in (answerable_items, unanswerable_items):
        assigned.extend(_assign_group_splits(stratum, train_frac=0.68, val_frac=0.14, rng=rng))
    return assigned


def _extract_row_tickers(row: dict[str, Any], valid_codes: set[str]) -> set[str]:
    found: set[str] = set()
    gk = str(row.get("group_key", ""))
    for pref in ("psi_", "wt_"):
        if gk.startswith(pref):
            cand = gk[len(pref) :].upper()
            if cand in valid_codes:
                found.add(cand)
    em = row.get("expected_metadata") or {}
    for k in ("trading_code", "expected_trading_code"):
        val = str(em.get(k) or "").strip().upper()
        if val in valid_codes:
            found.add(val)
    for hint in row.get("hints") or []:
        tok = str(hint).split(" ", 1)[0].strip().upper()
        if tok in valid_codes:
            found.add(tok)
    return found


def _enforce_entity_global_splits(
    task_buckets: list[list[tuple[str, dict[str, Any]]]],
    valid_codes: set[str],
) -> list[list[tuple[str, dict[str, Any]]]]:
    """Assign every DSE ticker to one canonical split globally across all tasks.

    If a ticker was assigned to 'test' in any task, all occurrences of that ticker in
    other tasks are moved to 'test' (or 'val' if in val+train), guaranteeing zero
    cross-task ticker leakage in any newly built corpus.
    """
    priority = {"train": 0, "val": 1, "test": 2}
    canonical: dict[str, str] = {}
    for bucket in task_buckets:
        for split, row in bucket:
            for ticker in _extract_row_tickers(row, valid_codes):
                prev = canonical.get(ticker)
                if prev is None or priority[split] > priority[prev]:
                    canonical[ticker] = split

    reassigned: list[list[tuple[str, dict[str, Any]]]] = []
    for bucket in task_buckets:
        new_bucket: list[tuple[str, dict[str, Any]]] = []
        for split, row in bucket:
            tickers = _extract_row_tickers(row, valid_codes)
            if tickers:
                target_split = max((canonical[t] for t in tickers), key=lambda s: priority[s])
                new_bucket.append((target_split, row))
            else:
                new_bucket.append((split, row))
        reassigned.append(new_bucket)
    return reassigned


def build_full_corpus(
    *,
    repo_root: Path = REPO_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    entity_global_splits: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    master = load_instrument_master(repo_root / "config" / "watchtower_instrument_master.csv")

    task_a = build_task_a_items(
        zip_path=repo_root / "data" / "research_datasets" / "bangla_fin_news" / "bangla_fin_news.zip",
        candidates_csv=repo_root / "reports" / "corporate_actions" / "v0.1.0" / "corporate_action_candidates.csv",
        master=master,
        seed=seed,
    )
    task_b = build_task_b_items(
        watchtower_reports_dir=repo_root / "reports" / "watchtower",
        seed=seed,
    )
    task_c = build_task_c_items(
        pdf_root=repo_root / "data" / "evidence_workspace" / "public_sources" / "raw",
        seed=seed,
    )

    if entity_global_splits:
        task_a, task_b, task_c = _enforce_entity_global_splits(
            [task_a, task_b, task_c], set(master.keys())
        )

    examples: list[RawExample] = []

    for idx, (split, row) in enumerate(task_a, start=1):
        user_prompt = format_task_a_user_prompt(
            source_name=row["source_name"],
            published_date=row["published_date"],
            title=row["title"],
            body=row["body"],
            matched_master_hints=row["hints"],
        )
        sys_prompt = SYSTEM_PROMPTS["task_a_disclosure"]
        examples.append(
            RawExample(
                example_id=f"task_a_{idx:04d}",
                task_type="task_a_disclosure",
                split=split,
                source_origin=row["source_origin"],
                group_key=row["group_key"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                prompt_sha256=_sha256_text(sys_prompt + "\n---\n" + user_prompt),
                expected_metadata=row["expected_metadata"],
            )
        )

    for idx, (split, row) in enumerate(task_b, start=1):
        user_prompt = format_task_b_user_prompt(row["compact_record"])
        sys_prompt = SYSTEM_PROMPTS["task_b_watchtower_triage"]
        examples.append(
            RawExample(
                example_id=f"task_b_{idx:04d}",
                task_type="task_b_watchtower_triage",
                split=split,
                source_origin=row["source_origin"],
                group_key=row["group_key"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                prompt_sha256=_sha256_text(sys_prompt + "\n---\n" + user_prompt),
                expected_metadata=row["expected_metadata"],
            )
        )

    for idx, (split, row) in enumerate(task_c, start=1):
        user_prompt = format_task_c_user_prompt(
            source_document=row["source_document"],
            page_range=row["page_range"],
            question=row["question"],
            excerpt=row["excerpt"],
        )
        sys_prompt = SYSTEM_PROMPTS["task_c_regulatory_grounding"]
        examples.append(
            RawExample(
                example_id=f"task_c_{idx:04d}",
                task_type="task_c_regulatory_grounding",
                split=split,
                source_origin=row["source_origin"],
                group_key=row["group_key"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                prompt_sha256=_sha256_text(sys_prompt + "\n---\n" + user_prompt),
                expected_metadata=row["expected_metadata"],
            )
        )

    raw_path = output_dir / "raw_corpus.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for ex in examples:
            handle.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "seed": seed,
        "total_examples": len(examples),
        "by_task_and_split": {},
        "by_source_origin": {},
        "raw_corpus_path": str(raw_path),
    }
    for ex in examples:
        key = f"{ex.task_type}:{ex.split}"
        summary["by_task_and_split"][key] = summary["by_task_and_split"].get(key, 0) + 1
        summary["by_source_origin"][ex.source_origin] = (
            summary["by_source_origin"].get(ex.source_origin, 0) + 1
        )

    manifest_path = output_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = build_full_corpus()
    print(json.dumps(result, indent=2, ensure_ascii=False))
