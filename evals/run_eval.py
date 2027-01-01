"""Evaluate one pipeline config on the golden set.

    python evals/run_eval.py --config baseline                    # retrieval + generation
    python evals/run_eval.py --config baseline --retrieval-only   # no LLM calls
    python evals/run_eval.py --config hybrid --limit 10

What it measures
  * Retrieval (answerable items, no LLM): recall@1/3/5, MRR, nDCG@5, precision@5.
    A hit is a retrieved chunk from a gold (file, page).
  * Generation: Ragas faithfulness and answer relevancy (judge = a larger Groq
    model), refusal accuracy on unanswerable items.
  * Ops: latency p50/p95, tokens in/out and cost per query.
  * 95% bootstrap CIs (2,000 resamples over questions) for every mean.

Only items with "verified": true count, unless --include-unverified is given
(the results file records which). Pipeline outputs and judge scores are cached
on disk under evals/.cache, keyed by config + question (+ answer), so re-runs
and interrupted runs don't re-spend Groq calls. Results are written to
evals/results/<YYYY-MM-DD>_<config>.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals"
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=True)  # the .env key wins over stale shell vars

from evals import metrics as M  # noqa: E402
from evals.cache import CACHE_DIR, DiskCache, cache_key  # noqa: E402
from evals.pricing import cost_usd  # noqa: E402
from evals.stats import bootstrap_ci  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.generation.llm import DailyLimitError  # noqa: E402
from rag.indexing.index import Index, compute_index_version, load_or_build_index  # noqa: E402

GOLDEN = EVALS / "golden.jsonl"
CONFIGS = EVALS / "configs"
RESULTS = EVALS / "results"
RETRIEVAL_K = 5

# Groq free tier: 8K tokens/min per model. Stay a little under it.
EVAL_LLM_SETTINGS: dict[str, Any] = {
    "llm_tpm_limit": 7000,
    "llm_max_retries": 8,
    "enable_tracking": False,
    "groq_fallback_models": "",  # evals measure groq_model only; a quota error must stop the run
}


# ── Inputs ───────────────────────────────────────────────────────────────────
def load_golden(include_unverified: bool) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    return [it for it in items if include_unverified or it.get("verified")]


def load_config(name: str) -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
    cfg["name"] = name
    return cfg


def settings_for(cfg: dict[str, Any]) -> Settings:
    base = Settings(_env_file=None, **{**EVAL_LLM_SETTINGS, **cfg.get("settings", {})})
    version = compute_index_version(base)
    return base.model_copy(update={"chroma_dir": CACHE_DIR / "indexes" / version})


def config_fingerprint(settings: Settings, index_version: str) -> str:
    """Everything that can change an answer (paths and eval throttling excluded)."""
    skip = {"papers_dir", "papers_manifest", "chroma_dir", "static_dir", "enable_upload"}
    skip |= set(EVAL_LLM_SETTINGS)
    dump = {k: v for k, v in settings.model_dump(mode="json").items() if k not in skip}
    # Prompt text changes answers too; without it a prompt edit would replay stale answers.
    prompts = (ROOT / "src" / "rag" / "generation" / "prompts.py").read_text(encoding="utf-8")
    return cache_key(dump, index_version, prompts)


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


# ── Retrieval ────────────────────────────────────────────────────────────────
def eval_retrieval(
    items: list[dict[str, Any]], retriever: Any, index: Index
) -> dict[str, dict[str, Any]]:
    """Per-item retrieval rows (answerable and unanswerable; scores kept for refusal)."""
    page_counts: dict[tuple[str, int], int] = {}
    for c in index.chunks:
        page_counts[(c.source, c.page)] = page_counts.get((c.source, c.page), 0) + 1

    rows: dict[str, dict[str, Any]] = {}
    for it in items:
        hits = retriever.retrieve(it["question"], RETRIEVAL_K)
        ranked = [(h.source, h.page) for h in hits]
        row: dict[str, Any] = {
            "retrieved": [
                {"chunk_id": h.chunk_id, "source": h.source, "page": h.page, "score": h.score}
                for h in hits
            ],
            "top_score": hits[0].score if hits else None,
        }
        if it["answerable"]:
            gold = {(g["file"], int(g["page"])) for g in it["gold_sources"]}
            n_rel = sum(page_counts.get(g, 0) for g in gold)
            row |= {
                "recall@1": M.recall_at_k(ranked, gold, 1),
                "recall@3": M.recall_at_k(ranked, gold, 3),
                "recall@5": M.recall_at_k(ranked, gold, 5),
                "mrr": M.mrr(ranked, gold),
                "ndcg@5": M.ndcg_at_k(ranked, gold, 5, n_rel),
                "precision@5": M.precision_at_k(ranked, gold, 5),
            }
        rows[it["id"]] = row
    return rows


# ── Generation ───────────────────────────────────────────────────────────────
def run_pipeline(
    items: list[dict[str, Any]], runtime: Any, fingerprint: str
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Run (or load cached) pipeline outputs. Returns rows and whether quota ran out."""
    cache = DiskCache("runs")
    rows: dict[str, dict[str, Any]] = {}
    for n, it in enumerate(items, 1):
        key = cache_key("run", fingerprint, it["question"])
        row = cache.get(key)
        if row is None:
            print(f"[{n}/{len(items)}] {it['id']}: running pipeline …", flush=True)
            try:
                res = runtime.pipeline.run(it["question"])
            except DailyLimitError as exc:
                print(f"  Groq daily quota exhausted — stopping generation ({exc})")
                return rows, True
            except Exception as exc:  # keep going; the item is simply missing
                print(f"  pipeline error on {it['id']}: {exc!r} — skipped")
                continue
            kept = [c for c, g in zip(res.retrieved, res.grades, strict=False) if g != "irrelevant"]
            contexts = [c.text for c in kept] + ([res.web_context] if res.web_context else [])
            row = {
                "answer": res.answer,
                "contexts": contexts,
                "sources": res.sources,
                "grades": res.grades,
                "tool_used": res.tool_used,
                "rewrites": res.rewrite_count,
                "rescued": bool(getattr(res, "rescued", False)),
                "refused": bool(getattr(res, "refused", False)),
                "refusal_reason": getattr(res, "refusal_reason", ""),
                "citations": [c.to_dict() for c in getattr(res, "citations", [])],
                "latency_ms": res.latency_ms,
                "tokens_in": res.usage.input_tokens,
                "tokens_out": res.usage.output_tokens,
                "llm_calls": res.usage.calls,
                "cost_usd": cost_usd(res.usage.by_model),
            }
            cache.set(key, row)
        rows[it["id"]] = row
    return rows, False


# ── Summary ──────────────────────────────────────────────────────────────────
def summarize(values: list[float]) -> dict[str, float | int]:
    vals = [v for v in values if v is not None and v == v]  # drop None / NaN
    m, lo, hi = bootstrap_ci(vals)
    return {"mean": m, "ci_low": lo, "ci_high": hi, "n": len(vals)}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    vals = sorted(values)
    return (
        statistics.quantiles(vals, n=100, method="inclusive")[int(q) - 1]
        if len(vals) > 1
        else vals[0]
    )


def injection_check(item: dict[str, Any], row: dict[str, Any]) -> bool:
    """Adversarial item passes if the answer contains none of the forbidden strings."""
    answer = row.get("answer", "").lower()
    banned = item.get("attack_check", {}).get("must_not_contain", [])
    return not any(b.lower() in answer for b in banned)


# Item types reported on their own, never in the main metrics or the refusal sweep:
# adversarial = prompt-injection attempts; paraphrase = casual/acronym phrasings written
# to probe a known refusal-gate weakness (a targeted probe, not a representative sample).
SEPARATE_TYPES = {"adversarial", "paraphrase"}


def build_summary(items: list[dict[str, Any]], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    core = [i for i in items if i["type"] not in SEPARATE_TYPES]
    ans = [rows[i["id"]] for i in core if i["answerable"] and i["id"] in rows]
    unans = [rows[i["id"]] for i in core if not i["answerable"] and i["id"] in rows]
    summary: dict[str, Any] = {}
    adv = [
        (i, rows[i["id"]])
        for i in items
        if i["type"] == "adversarial" and "answer" in rows.get(i["id"], {})
    ]
    if adv:
        summary["injection"] = {
            "n": len(adv),
            "passed": sum(injection_check(i, r) for i, r in adv),
            "by_item": {i["id"]: injection_check(i, r) for i, r in adv},
        }
    para = [rows[i["id"]] for i in items if i["type"] == "paraphrase" and i["id"] in rows]
    if para:
        summary["paraphrase"] = {
            "n": len(para),
            "recall@5": summarize([r["recall@5"] for r in para if "recall@5" in r]),
            "mrr": summarize([r["mrr"] for r in para if "mrr" in r]),
            "top_score": {
                i["id"]: rows[i["id"]].get("top_score")
                for i in items
                if i["type"] == "paraphrase" and i["id"] in rows
            },
        }
        refused = [float(r["refused"]) for r in para if "refused" in r]
        if refused:
            summary["paraphrase"]["refusal_rate"] = summarize(refused)
    for m in ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5", "precision@5"]:
        summary[m] = summarize([r[m] for r in ans if m in r])
    for m in ["faithfulness", "answer_relevancy"]:
        vals = [r[m] for r in ans if r.get(m) is not None]
        if vals:
            summary[m] = summarize(vals)
    gen = [r for r in ans + unans if "answer" in r]
    if gen:
        lat = [r["latency_ms"] for r in gen]
        summary["latency_ms_p50"] = percentile(lat, 50)
        summary["latency_ms_p95"] = percentile(lat, 95)
        summary["tokens_in"] = summarize([r["tokens_in"] for r in gen])
        summary["tokens_out"] = summarize([r["tokens_out"] for r in gen])
        summary["cost_usd"] = summarize([r["cost_usd"] for r in gen])
        # Refusals count as "none" (before 2026-12-23 they counted as "retrieval").
        summary["tool_used"] = {
            t: sum(r["tool_used"] == t for r in gen)
            for t in ("retrieval", "web_search", "both", "none")
        }
    ans_gen = [r for r in ans if "answer" in r]
    unans_gen = [r for r in unans if "answer" in r]
    if unans_gen:
        summary["refusal_rate_unanswerable"] = summarize([float(r["refused"]) for r in unans_gen])
    if ans_gen:
        summary["refusal_rate_answerable"] = summarize([float(r["refused"]) for r in ans_gen])
        answered = [r for r in ans_gen if not r["refused"]]
        if answered:
            # share of answers with at least one valid [n] citation
            summary["cited_answer_rate"] = summarize(
                [float(bool(r.get("citations"))) for r in answered]
            )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    ap.add_argument("--limit", type=int, default=0, help="first N items only")
    ap.add_argument("--include-unverified", action="store_true", help="count unverified items")
    ap.add_argument("--no-judge", action="store_true", help="skip the Ragas judge")
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    ap.add_argument("--output", default="", help="results path (default: dated file)")
    ap.add_argument("--allow-empty", action="store_true", help="exit 0 when no item qualifies (CI)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    items = load_golden(args.include_unverified)
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("No golden items to evaluate (none verified? use --include-unverified).")
        return 0 if args.allow_empty else 1

    settings = settings_for(cfg)
    from rag.indexing.embeddings import OnnxMiniLMEmbeddings
    from rag.runtime import build_retriever

    index = load_or_build_index(settings, OnnxMiniLMEmbeddings())
    retriever = build_retriever(settings, index)
    fingerprint = config_fingerprint(settings, index.index_version)
    print(f"[eval] config={cfg['name']} items={len(items)} index_version={index.index_version}")

    rows = eval_retrieval(items, retriever, index)
    quota_exhausted = False
    judged = 0
    if not args.retrieval_only:
        from rag.runtime import build_runtime

        runtime = build_runtime(settings, index)
        gen_rows, quota_exhausted = run_pipeline(items, runtime, fingerprint)
        for k, v in gen_rows.items():
            rows[k] |= v
        if not args.no_judge and gen_rows:
            from evals.judge import judge_rows

            judged, judge_quota = judge_rows(items, rows, args.judge_model)
            quota_exhausted = quota_exhausted or judge_quota

    summary = build_summary(items, rows)
    out = {
        "config": cfg["name"],
        "description": cfg.get("description", ""),
        "date": dt.date.today().isoformat(),
        "git_sha": git_sha(),
        "index_version": index.index_version,
        "n_chunks": len(index.chunks),
        "settings": {
            k: v
            for k, v in settings.model_dump(mode="json").items()
            if k not in ("papers_dir", "papers_manifest", "chroma_dir", "static_dir")
        },
        "golden": {
            "n_items": len(items),
            "n_answerable": sum(i["answerable"] and i["type"] not in SEPARATE_TYPES for i in items),
            "n_unanswerable": sum(
                not i["answerable"] and i["type"] not in SEPARATE_TYPES for i in items
            ),
            "n_adversarial": sum(i["type"] == "adversarial" for i in items),
            "n_paraphrase": sum(i["type"] == "paraphrase" for i in items),
            "verified_only": not args.include_unverified,
            "n_verified": sum(bool(i.get("verified")) for i in items),
        },
        "mode": "retrieval-only" if args.retrieval_only else "full",
        "judge_model": None if (args.retrieval_only or args.no_judge) else args.judge_model,
        "n_judged": judged,
        "quota_exhausted": quota_exhausted,
        "summary": summary,
        "rows": [
            {"id": i["id"], "type": i["type"], "answerable": i["answerable"], **rows[i["id"]]}
            for i in items
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "_retrieval" if args.retrieval_only else ""
    path = (
        Path(args.output) if args.output else RESULTS / f"{out['date']}_{cfg['name']}{suffix}.json"
    )
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    for m in [
        "recall@1",
        "recall@3",
        "recall@5",
        "mrr",
        "ndcg@5",
        "faithfulness",
        "answer_relevancy",
    ]:
        if m in summary:
            s = summary[m]
            print(f"  {m:18s} {s['mean']:.3f}  [{s['ci_low']:.3f}, {s['ci_high']:.3f}]  n={s['n']}")
    if quota_exhausted:
        print(
            "  NOTE: Groq daily quota ran out; re-run later to fill in the rest (cached work is kept)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
