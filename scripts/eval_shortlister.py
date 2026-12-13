#!/usr/bin/env python3
"""Offline retrieval benchmark comparing Baseline Dense vs. Hybrid RRF ToolShortlister.

Extracts tool schemas directly from the local FastAPI domain routers
(no Podman containers or LLM API calls required) and evaluates Recall@5,
Recall@15, and MRR against ground-truth tool calls in
capability_2_dashboard_apis and capability_3_multihop_reasoning.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.components.tool_shortlister import ToolShortlister
from environment.m3.rest.mcp_server import FastAPIMCPServer

DEFAULT_DOMAINS = ["hockey", "address", "airline", "cars", "disney"]
DEFAULT_CAPABILITIES = [
    "capability_2_dashboard_apis",
    "capability_3_multihop_reasoning",
]


def load_domain_tools(domain: str) -> list[dict[str, Any]]:
    """Extract tool dicts (name, description, inputSchema) from a domain router."""
    module = importlib.import_module(f"environment.m3.rest.server.{domain}")
    fastapi_app = FastAPI()
    fastapi_app.include_router(module.app)
    openapi_spec = fastapi_app.openapi()

    mcp_server = FastAPIMCPServer(domains=[domain])
    mcp_tools = mcp_server.convert_openapi_to_mcp_tools(openapi_spec)
    return [
        {
            "name": t.name,
            "description": t.description or "",
            "inputSchema": getattr(t, "inputSchema", None) or {},
        }
        for t in mcp_tools
    ]


def load_ground_truth_queries(
    data_dir: Path,
    domain: str,
    capabilities: list[str],
) -> list[dict[str, Any]]:
    """Load (capability, query, gt_tools) records for a domain."""
    records: list[dict[str, Any]] = []
    for split_dir in sorted(data_dir.iterdir()) if data_dir.exists() else []:
        if not split_dir.is_dir():
            continue
        for cap in capabilities:
            gt_path = split_dir / cap / "output" / f"{domain}.json"
            if not gt_path.exists():
                continue
            with gt_path.open("r", encoding="utf-8") as f:
                items = json.load(f)
            for item in items:
                for turn in item.get("output", []):
                    query = turn.get("query", "")
                    tool_calls = turn.get("sequence", {}).get("tool_call", [])
                    gt_names = list(
                        dict.fromkeys(
                            tc["name"] for tc in tool_calls if tc.get("name")
                        )
                    )
                    if query and gt_names:
                        records.append(
                            {
                                "split": split_dir.name,
                                "capability": cap,
                                "uuid": item.get("uuid", ""),
                                "query": query,
                                "gt_tools": gt_names,
                            }
                        )
    return records


def rank_baseline_dense(
    model: Any,
    tool_embs_normed: np.ndarray,
    candidate_indices: list[int],
    pinned_names: list[str],
    candidate_names: list[str],
    query: str,
) -> list[str]:
    """Original baseline ranking: dense cosine similarity over 'name: description'."""
    if not candidate_names:
        return pinned_names
    query_emb = model.encode([query], convert_to_numpy=True)
    q_norm = np.linalg.norm(query_emb, axis=1, keepdims=True)
    q_normed = query_emb / np.where(q_norm == 0, 1, q_norm)

    cand_embs = tool_embs_normed[candidate_indices]
    sims = (cand_embs @ q_normed.T).reshape(-1)
    order = np.argsort(sims)[::-1]
    return pinned_names + [candidate_names[int(i)] for i in order]


def score_ranking(ranked_names: list[str], gt_tools: list[str]) -> tuple[float, float, float]:
    """Compute (Recall@5, Recall@15, RR) for a single ranked tool list."""
    gt_set = set(gt_tools)
    r5 = len(gt_set & set(ranked_names[:5])) / len(gt_set)
    r15 = len(gt_set & set(ranked_names[:15])) / len(gt_set)

    rr = 0.0
    for idx, name in enumerate(ranked_names, start=1):
        if name in gt_set:
            rr = 1.0 / idx
            break
    return r5, r15, rr


def evaluate_domain(
    shortlister: ToolShortlister,
    domain: str,
    data_dir: Path,
    capabilities: list[str],
) -> dict[str, Any]:
    """Evaluate Baseline Dense vs. Hybrid RRF on a single domain."""
    tools = load_domain_tools(domain)
    records = load_ground_truth_queries(data_dir, domain, capabilities)
    if not records:
        return {
            "domain": domain,
            "num_tools": len(tools),
            "num_queries": 0,
            "baseline": None,
            "hybrid": None,
            "by_capability": {},
        }

    # Prepare Baseline Dense embeddings (raw "name: description")
    baseline_texts = [f"{t['name']}: {t['description']}" for t in tools]
    base_embs = shortlister.model.encode(baseline_texts, convert_to_numpy=True)
    base_norms = np.linalg.norm(base_embs, axis=1, keepdims=True)
    base_embs_normed = base_embs / np.where(base_norms == 0, 1, base_norms)

    pinned_names = [t["name"] for t in tools if t["name"].startswith("query_")]
    candidate_indices = [
        i for i, t in enumerate(tools) if not t["name"].startswith("query_")
    ]
    candidate_names = [tools[i]["name"] for i in candidate_indices]

    # Prepare Hybrid RRF index
    shortlister.encode_tools(tools)

    base_scores: dict[str, list[float]] = {"r5": [], "r15": [], "mrr": []}
    hyb_scores: dict[str, list[float]] = {"r5": [], "r15": [], "mrr": []}
    by_cap: dict[str, dict[str, dict[str, list[float]]]] = {}

    for rec in records:
        query = rec["query"]
        gt_tools = rec["gt_tools"]

        base_ranked = rank_baseline_dense(
            shortlister.model,
            base_embs_normed,
            candidate_indices,
            pinned_names,
            candidate_names,
            query,
        )
        b_r5, b_r15, b_rr = score_ranking(base_ranked, gt_tools)
        base_scores["r5"].append(b_r5)
        base_scores["r15"].append(b_r15)
        base_scores["mrr"].append(b_rr)

        hyb_ranked = [t["name"] for t in shortlister.rank_all(query, tools)]
        h_r5, h_r15, h_rr = score_ranking(hyb_ranked, gt_tools)
        hyb_scores["r5"].append(h_r5)
        hyb_scores["r15"].append(h_r15)
        hyb_scores["mrr"].append(h_rr)

        cap_bucket = by_cap.setdefault(
            rec["capability"],
            {
                "baseline": {"r5": [], "r15": [], "mrr": []},
                "hybrid": {"r5": [], "r15": [], "mrr": []},
            },
        )
        cap_bucket["baseline"]["r5"].append(b_r5)
        cap_bucket["baseline"]["r15"].append(b_r15)
        cap_bucket["baseline"]["mrr"].append(b_rr)
        cap_bucket["hybrid"]["r5"].append(h_r5)
        cap_bucket["hybrid"]["r15"].append(h_r15)
        cap_bucket["hybrid"]["mrr"].append(h_rr)

    def _agg(bucket: dict[str, list[float]]) -> dict[str, float]:
        return {
            "r5": float(np.mean(bucket["r5"])),
            "r15": float(np.mean(bucket["r15"])),
            "mrr": float(np.mean(bucket["mrr"])),
        }

    cap_summary = {
        cap: {
            "num_queries": len(vals["baseline"]["r5"]),
            "baseline": _agg(vals["baseline"]),
            "hybrid": _agg(vals["hybrid"]),
        }
        for cap, vals in by_cap.items()
    }

    return {
        "domain": domain,
        "num_tools": len(tools),
        "num_queries": len(records),
        "baseline": _agg(base_scores),
        "hybrid": _agg(hyb_scores),
        "by_capability": cap_summary,
    }


def print_comparison_table(results: list[dict[str, Any]]) -> None:
    """Print a side-by-side Baseline Dense vs. Hybrid RRF metrics table."""
    header = (
        f"{'Domain':<10} | {'Tools':>5} | {'Q':>3} | "
        f"{'Base R@5':>8} | {'Hyb R@5':>8} | "
        f"{'Base R@15':>9} | {'Hyb R@15':>9} | "
        f"{'Base MRR':>8} | {'Hyb MRR':>8}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    tot_q = 0
    sums = {k: 0.0 for k in ("b_r5", "h_r5", "b_r15", "h_r15", "b_mrr", "h_mrr")}

    for row in results:
        if row["num_queries"] == 0:
            print(
                f"{row['domain']:<10} | {row['num_tools']:>5} | {0:>3} | "
                f"{'N/A':>8} | {'N/A':>8} | {'N/A':>9} | {'N/A':>9} | {'N/A':>8} | {'N/A':>8}"
            )
            continue

        q = row["num_queries"]
        b, h = row["baseline"], row["hybrid"]
        tot_q += q
        sums["b_r5"] += b["r5"] * q
        sums["h_r5"] += h["r5"] * q
        sums["b_r15"] += b["r15"] * q
        sums["h_r15"] += h["r15"] * q
        sums["b_mrr"] += b["mrr"] * q
        sums["h_mrr"] += h["mrr"] * q

        print(
            f"{row['domain']:<10} | {row['num_tools']:>5} | {q:>3} | "
            f"{b['r5']:>8.4f} | {h['r5']:>8.4f} | "
            f"{b['r15']:>9.4f} | {h['r15']:>9.4f} | "
            f"{b['mrr']:>8.4f} | {h['mrr']:>8.4f}"
        )

    print(sep)
    if tot_q > 0:
        b_r5, h_r5 = sums["b_r5"] / tot_q, sums["h_r5"] / tot_q
        b_r15, h_r15 = sums["b_r15"] / tot_q, sums["h_r15"] / tot_q
        b_mrr, h_mrr = sums["b_mrr"] / tot_q, sums["h_mrr"] / tot_q
        print(
            f"{'OVERALL':<10} | {'-':>5} | {tot_q:>3} | "
            f"{b_r5:>8.4f} | {h_r5:>8.4f} | "
            f"{b_r15:>9.4f} | {h_r15:>9.4f} | "
            f"{b_mrr:>8.4f} | {h_mrr:>8.4f}"
        )
        print(
            f"{'DELTA':<10} | {'-':>5} | {tot_q:>3} | "
            f"{'':>8} | {h_r5 - b_r5:>+8.4f} | "
            f"{'':>9} | {h_r15 - b_r15:>+9.4f} | "
            f"{'':>8} | {h_mrr - b_mrr:>+8.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline Recall@K and MRR benchmark for ToolShortlister."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="Domains to evaluate (default: hockey address airline cars disney)",
    )
    parser.add_argument(
        "--capabilities",
        nargs="+",
        default=DEFAULT_CAPABILITIES,
        help="Capabilities to include",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Path to data directory (default: data/)",
    )
    parser.add_argument(
        "--model-name",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF smoothing constant (default: 60)",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=1.0,
        help="BM25 RRF weight (default: 1.0)",
    )
    args = parser.parse_args()

    shortlister = ToolShortlister(
        top_k=15,
        model_name=args.model_name,
        rrf_k=args.rrf_k,
        bm25_weight=args.bm25_weight,
    )
    results = [
        evaluate_domain(shortlister, domain, args.data_dir, args.capabilities)
        for domain in args.domains
    ]

    print(
        f"\nToolShortlister Side-by-Side Benchmark "
        f"(model={args.model_name}, rrf_k={args.rrf_k}, bm25_weight={args.bm25_weight})\n"
    )
    print_comparison_table(results)

    print("\nBreakdown by Capability:")
    for row in results:
        for cap, m in row["by_capability"].items():
            b, h = m["baseline"], m["hybrid"]
            print(
                f"  {row['domain']} / {cap} (n={m['num_queries']}): "
                f"R@5 {b['r5']:.4f} -> {h['r5']:.4f} ({h['r5']-b['r5']:+.4f}) | "
                f"R@15 {b['r15']:.4f} -> {h['r15']:.4f} ({h['r15']-b['r15']:+.4f}) | "
                f"MRR {b['mrr']:.4f} -> {h['mrr']:.4f} ({h['mrr']-b['mrr']:+.4f})"
            )


if __name__ == "__main__":
    main()
