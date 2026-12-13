#!/usr/bin/env python3
"""Offline retrieval benchmark for ToolShortlister across VAKRA domains.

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

DEFAULT_DOMAINS = ["hockey", "address", "airline", "formula_1"]
DEFAULT_CAPABILITIES = [
    "capability_2_dashboard_apis",
    "capability_3_multihop_reasoning",
]


def load_domain_tools(domain: str) -> list[dict[str, str]]:
    """Extract tool dicts (name, description) from a domain's FastAPI router."""
    module = importlib.import_module(f"environment.m3.rest.server.{domain}")
    fastapi_app = FastAPI()
    fastapi_app.include_router(module.app)
    openapi_spec = fastapi_app.openapi()

    mcp_server = FastAPIMCPServer(domains=[domain])
    mcp_tools = mcp_server.convert_openapi_to_mcp_tools(openapi_spec)
    return [
        {"name": t.name, "description": t.description or ""}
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


def rank_all_tools(
    shortlister: ToolShortlister,
    query: str,
    tools: list[dict[str, str]],
) -> list[str]:
    """Return all tool names ranked by ToolShortlister relevance."""
    pinned = [t for t in tools if shortlister._tool_name(t).startswith("query_")]
    candidates = [
        t for t in tools if not shortlister._tool_name(t).startswith("query_")
    ]
    if not candidates:
        return [shortlister._tool_name(t) for t in pinned]

    if (
        shortlister._tool_embeddings is not None
        and shortlister._tools is not None
        and len(shortlister._tools) == len(tools)
    ):
        candidate_indices = [
            i
            for i, t in enumerate(tools)
            if not shortlister._tool_name(t).startswith("query_")
        ]
        tool_embs = shortlister._tool_embeddings[candidate_indices]
    else:
        texts = [shortlister._tool_text(t) for t in candidates]
        tool_embs = shortlister.model.encode(texts, convert_to_numpy=True)

    query_emb = shortlister.model.encode([query], convert_to_numpy=True)
    tool_norms = np.linalg.norm(tool_embs, axis=1, keepdims=True)
    query_norm = np.linalg.norm(query_emb, axis=1, keepdims=True)
    tool_embs_normed = tool_embs / np.where(tool_norms == 0, 1, tool_norms)
    query_emb_normed = query_emb / np.where(query_norm == 0, 1, query_norm)

    similarities = (tool_embs_normed @ query_emb_normed.T).squeeze()
    if similarities.ndim == 0:
        similarities = np.array([float(similarities)])

    sorted_indices = np.argsort(similarities)[::-1]
    ranked = pinned + [candidates[int(i)] for i in sorted_indices]
    return [shortlister._tool_name(t) for t in ranked]


def evaluate_domain(
    shortlister: ToolShortlister,
    domain: str,
    data_dir: Path,
    capabilities: list[str],
) -> dict[str, Any]:
    """Evaluate Recall@5, Recall@15, and MRR for a single domain."""
    tools = load_domain_tools(domain)
    records = load_ground_truth_queries(data_dir, domain, capabilities)
    if not records:
        return {
            "domain": domain,
            "num_tools": len(tools),
            "num_queries": 0,
            "recall_at_5": None,
            "recall_at_15": None,
            "mrr": None,
            "by_capability": {},
        }

    shortlister.encode_tools(tools)

    r5_scores: list[float] = []
    r15_scores: list[float] = []
    mrr_scores: list[float] = []
    by_cap: dict[str, dict[str, list[float]]] = {}

    for rec in records:
        ranked_names = rank_all_tools(shortlister, rec["query"], tools)
        gt_set = set(rec["gt_tools"])

        top5 = set(ranked_names[:5])
        top15 = set(ranked_names[:15])
        r5 = len(gt_set & top5) / len(gt_set)
        r15 = len(gt_set & top15) / len(gt_set)

        rr = 0.0
        for idx, name in enumerate(ranked_names, start=1):
            if name in gt_set:
                rr = 1.0 / idx
                break

        r5_scores.append(r5)
        r15_scores.append(r15)
        mrr_scores.append(rr)

        cap = rec["capability"]
        bucket = by_cap.setdefault(cap, {"r5": [], "r15": [], "mrr": []})
        bucket["r5"].append(r5)
        bucket["r15"].append(r15)
        bucket["mrr"].append(rr)

    cap_summary = {
        cap: {
            "num_queries": len(vals["r5"]),
            "recall_at_5": float(np.mean(vals["r5"])),
            "recall_at_15": float(np.mean(vals["r15"])),
            "mrr": float(np.mean(vals["mrr"])),
        }
        for cap, vals in by_cap.items()
    }

    return {
        "domain": domain,
        "num_tools": len(tools),
        "num_queries": len(records),
        "recall_at_5": float(np.mean(r5_scores)),
        "recall_at_15": float(np.mean(r15_scores)),
        "mrr": float(np.mean(mrr_scores)),
        "by_capability": cap_summary,
    }


def print_table(results: list[dict[str, Any]]) -> None:
    """Print a formatted markdown summary table of retrieval metrics."""
    header = (
        f"{'Domain':<12} | {'Tools':>5} | {'Queries':>7} | "
        f"{'Recall@5':>8} | {'Recall@15':>9} | {'MRR':>8}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    total_q = 0
    weighted_r5 = 0.0
    weighted_r15 = 0.0
    weighted_mrr = 0.0

    for row in results:
        if row["num_queries"] == 0:
            print(
                f"{row['domain']:<12} | {row['num_tools']:>5} | {0:>7} | "
                f"{'N/A':>8} | {'N/A':>9} | {'N/A':>8}"
            )
            continue

        q = row["num_queries"]
        r5 = row["recall_at_5"]
        r15 = row["recall_at_15"]
        mrr = row["mrr"]
        total_q += q
        weighted_r5 += r5 * q
        weighted_r15 += r15 * q
        weighted_mrr += mrr * q

        print(
            f"{row['domain']:<12} | {row['num_tools']:>5} | {q:>7} | "
            f"{r5:>8.4f} | {r15:>9.4f} | {mrr:>8.4f}"
        )

    print(sep)
    if total_q > 0:
        print(
            f"{'OVERALL':<12} | {'-':>5} | {total_q:>7} | "
            f"{weighted_r5 / total_q:>8.4f} | "
            f"{weighted_r15 / total_q:>9.4f} | "
            f"{weighted_mrr / total_q:>8.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline Recall@K and MRR benchmark for ToolShortlister."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="Domains to evaluate (default: hockey address airline formula_1)",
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
    args = parser.parse_args()

    shortlister = ToolShortlister(top_k=15, model_name=args.model_name)
    results = [
        evaluate_domain(shortlister, domain, args.data_dir, args.capabilities)
        for domain in args.domains
    ]

    print(f"\nBaseline ToolShortlister ({args.model_name}) Retrieval Metrics\n")
    print_table(results)

    print("\nBreakdown by Capability:")
    for row in results:
        for cap, metrics in row["by_capability"].items():
            print(
                f"  {row['domain']} / {cap} (n={metrics['num_queries']}): "
                f"R@5={metrics['recall_at_5']:.4f}, "
                f"R@15={metrics['recall_at_15']:.4f}, "
                f"MRR={metrics['mrr']:.4f}"
            )


if __name__ == "__main__":
    main()
