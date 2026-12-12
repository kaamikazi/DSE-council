"""Free-tier Gemini teacher trace generator with verifier-filtered distillation export."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from .corpus_builder import DEFAULT_OUTPUT_DIR, REPO_ROOT
from .verifier import load_valid_trading_codes, verify_output

# A .env file to read GEMINI_API_KEY from when it is not already in the environment.
# Defaults to the repository's own (gitignored) .env; set GEMINI_ENV_FILE to use another.
DEFAULT_KEY_ENV_FILE = Path(os.environ.get("GEMINI_ENV_FILE") or REPO_ROOT / ".env")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _load_gemini_api_key(env_file: Path = DEFAULT_KEY_ENV_FILE) -> str:
    """Silently load GEMINI_API_KEY from environment or user's .env file (never log or print it)."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()
    if env_file.exists():
        vals = dotenv_values(env_file)
        loaded = vals.get("GEMINI_API_KEY") or vals.get("GOOGLE_API_KEY")
        if loaded:
            return str(loaded).strip()
    raise RuntimeError("GEMINI_API_KEY not found in environment or configured .env file")


def _call_gemini_once(
    client: httpx.Client,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_output_tokens: int = 2048,
) -> tuple[str, dict[str, Any], float]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
    }
    if "3.1" in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    t0 = time.perf_counter()
    resp = client.post(url, params={"key": api_key}, json=payload, timeout=60.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        # Never expose URL query params (which contain api_key) in error messages.
        err_body = resp.text[:400]
        raise httpx.HTTPStatusError(
            f"Gemini HTTP {resp.status_code}: {err_body}",
            request=httpx.Request("POST", url),
            response=resp,
        )
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data.get('promptFeedback')}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in parts if not p.get("thought")).strip()
    usage = data.get("usageMetadata") or {}
    return text, usage, elapsed_ms


def _load_existing_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cached[row["example_id"]] = row
    return cached


def generate_teacher_traces(
    *,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_root: Path = REPO_ROOT,
    primary_model: str = "gemini-3.1-flash-lite",
    fallback_model: str = "gemini-3.5-flash-lite",
    rpm_limit: float = 20.0,
    max_examples: int | None = None,
    only_splits: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    api_key = _load_gemini_api_key()
    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")

    raw_path = corpus_dir / "raw_corpus.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw corpus at {raw_path}. Run corpus_builder first.")

    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if only_splits:
        raw_rows = [r for r in raw_rows if r["split"] in only_splits]
    if max_examples is not None:
        raw_rows = raw_rows[:max_examples]

    cache_path = corpus_dir / "teacher_raw_responses.jsonl"
    cached = _load_existing_cache(cache_path)

    # Maintain independent per-model RPM buckets (each <= 12 RPM safely within free tier)
    models_pool = [primary_model] if fallback_model == primary_model else [primary_model, fallback_model]
    exhausted_models: set[str] = set()
    last_call_by_model: dict[str, float] = {m: 0.0 for m in models_pool}
    per_model_interval = 60.0 / max(1.0, min(12.0, rpm_limit / max(1, len(models_pool))))
    rr_idx = 0
    newly_generated = 0
    errors = 0

    with httpx.Client() as client, cache_path.open("a", encoding="utf-8") as out_handle:
        for idx, row in enumerate(raw_rows, start=1):
            ex_id = row["example_id"]
            if ex_id in cached and cached[ex_id].get("prompt_sha256") == row["prompt_sha256"]:
                continue

            avail = [m for m in models_pool if m not in exhausted_models]
            if not avail:
                print("[STOP] All configured free-tier Gemini models exhausted daily quota; exporting cached progress.")
                break

            raw_output = ""
            usage: dict[str, Any] = {}
            latency_ms = 0.0
            used_model = avail[rr_idx % len(avail)]
            rr_idx += 1
            succeeded = False

            for attempt in range(4):
                now = time.perf_counter()
                wait_s = per_model_interval - (now - last_call_by_model.get(used_model, 0.0))
                if wait_s > 0:
                    time.sleep(wait_s)
                try:
                    last_call_by_model[used_model] = time.perf_counter()
                    raw_output, usage, latency_ms = _call_gemini_once(
                        client,
                        api_key=api_key,
                        model=used_model,
                        system_prompt=row["system_prompt"] + "\nReturn ONE single JSON object (never a JSON array).",
                        user_prompt=row["user_prompt"],
                    )
                    succeeded = True
                    break
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code if exc.response is not None else 0
                    if status == 429:
                        body_lower = (exc.response.text if exc.response is not None else "").lower()
                        if "perday" in body_lower or "daily" in body_lower:
                            print(f"[INFO] Daily quota hit for {used_model}; marking exhausted.")
                            exhausted_models.add(used_model)
                            rem = [m for m in models_pool if m not in exhausted_models]
                            if not rem:
                                break
                            used_model = rem[0]
                        else:
                            time.sleep(min(30.0, 8.0 * (attempt + 1)))
                    elif status in {500, 502, 503, 504}:
                        time.sleep(5.0 * (attempt + 1))
                    else:
                        print(f"[WARN] Non-retryable HTTP {status} on {ex_id} ({used_model})")
                        break
                except Exception as exc:
                    print(f"[WARN] Error on {ex_id} attempt {attempt + 1}: {type(exc).__name__}")
                    time.sleep(3.0 * (attempt + 1))

            if not succeeded:
                errors += 1
                continue

            ver = verify_output(
                task_type=row["task_type"],
                raw_text=raw_output,
                source_input=row["user_prompt"],
                valid_codes=valid_codes,
                expected_metadata=row.get("expected_metadata"),
            )

            record = {
                "example_id": ex_id,
                "task_type": row["task_type"],
                "split": row["split"],
                "source_origin": row["source_origin"],
                "group_key": row["group_key"],
                "prompt_sha256": row["prompt_sha256"],
                "teacher_model": used_model,
                "latency_ms": round(latency_ms, 2),
                "usage": usage,
                "raw_output": raw_output,
                "verifier_passed": ver.passed,
                "verifier_checks": ver.checks,
                "verifier_violations": ver.violations,
                "parsed_output": ver.parsed_output,
            }
            out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_handle.flush()
            cached[ex_id] = record
            newly_generated += 1

            if newly_generated % 20 == 0:
                print(
                    f"[PROGRESS] {idx}/{len(raw_rows)} processed | newly_generated={newly_generated} | "
                    f"model={used_model} | last_pass={ver.passed}"
                )

    export_summary = export_verified_splits(corpus_dir=corpus_dir, repo_root=repo_root)
    export_summary["newly_generated"] = newly_generated
    export_summary["errors"] = errors
    return export_summary


def export_verified_splits(
    *,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Re-verify cached teacher outputs and export ChatML train/val/test JSONL files."""
    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")
    raw_by_id = {
        r["example_id"]: r
        for r in (
            json.loads(line)
            for line in (corpus_dir / "raw_corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    cached = _load_existing_cache(corpus_dir / "teacher_raw_responses.jsonl")

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    stats: dict[str, Any] = {
        "total_cached": 0,
        "total_passed": 0,
        "total_rejected": 0,
        "by_task": {},
        "by_model": {},
        "violation_counts": {},
        "exported_counts": {},
    }

    for ex_id in sorted(cached.keys()):
        if ex_id not in raw_by_id:
            continue
        raw_ex = raw_by_id[ex_id]
        t_rec = cached[ex_id]
        ver = verify_output(
            task_type=raw_ex["task_type"],
            raw_text=t_rec["raw_output"],
            source_input=raw_ex["user_prompt"],
            valid_codes=valid_codes,
            expected_metadata=raw_ex.get("expected_metadata"),
        )
        stats["total_cached"] += 1
        t_model = t_rec.get("teacher_model", "unknown")
        stats["by_model"][t_model] = stats["by_model"].get(t_model, 0) + 1

        task_bucket = stats["by_task"].setdefault(
            raw_ex["task_type"], {"total": 0, "passed": 0, "rejected": 0}
        )
        task_bucket["total"] += 1
        if ver.passed and ver.parsed_output is not None:
            stats["total_passed"] += 1
            task_bucket["passed"] += 1
            canonical_json = json.dumps(ver.parsed_output, ensure_ascii=False)
            splits[raw_ex["split"]].append(
                {
                    "example_id": ex_id,
                    "task_type": raw_ex["task_type"],
                    "split": raw_ex["split"],
                    "source_origin": raw_ex["source_origin"],
                    "group_key": raw_ex["group_key"],
                    "teacher_model": t_model,
                    "expected_metadata": raw_ex["expected_metadata"],
                    "messages": [
                        {"role": "system", "content": raw_ex["system_prompt"]},
                        {"role": "user", "content": raw_ex["user_prompt"]},
                        {"role": "assistant", "content": canonical_json},
                    ],
                    "gold_output": ver.parsed_output,
                }
            )
        else:
            stats["total_rejected"] += 1
            task_bucket["rejected"] += 1
            for v in ver.violations:
                vkey = v.split(":")[0]
                stats["violation_counts"][vkey] = stats["violation_counts"].get(vkey, 0) + 1

    for split_name, rows in splits.items():
        out_path = corpus_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for item in rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        stats["exported_counts"][split_name] = len(rows)

    stats["teacher_pass_rate_pct"] = (
        round(100.0 * stats["total_passed"] / stats["total_cached"], 2)
        if stats["total_cached"]
        else 0.0
    )

    report_dir = repo_root / "reports" / "llm_distillation"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "distillation_filter_report.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verifier-filtered Gemini teacher traces.")
    parser.add_argument("--primary-model", default="gemini-3.1-flash-lite")
    parser.add_argument("--fallback-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--rpm", type=float, default=20.0)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    if args.export_only:
        summary = export_verified_splits()
    else:
        summary = generate_teacher_traces(
            primary_model=args.primary_model,
            fallback_model=args.fallback_model,
            rpm_limit=args.rpm,
            max_examples=args.max_examples,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
