#!/usr/bin/env python3
"""Offline retrieval benchmark & bm25_weight sweep for ToolShortlister.

Evaluates Baseline (Dense Name+Desc), Single-Query Hybrid RRF, and Multi-Clause
Hybrid RRF across all downloaded VAKRA domains (no Podman or LLM calls).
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
SWEEP_WEIGHTS = [0.3, 0.5, 0.7, 1.0]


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


def evaluate_config(
    shortlister: ToolShortlister,
    domain_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Evaluate a ToolShortlister config across all cached domains."""
    per_domain: list[dict[str, Any]] = []
    tot_q = 0
    sums = {"r5": 0.0, "r15": 0.0, "mrr": 0.0}

    for domain, (tools, records) in domain_cache.items():
        if not records:
            continue
        shortlister.encode_tools(tools)
        r5s, r15s, mrrs = [], [], []
        by_cap: dict[str, dict[str, list[float]]] = {}

        for rec in records:
            ranked = [t["name"] for t in shortlister.rank_all(rec["query"], tools)]
            r5, r15, rr = score_ranking(ranked, rec["gt_tools"])
            r5s.append(r5)
            r15s.append(r15)
            mrrs.append(rr)

            bucket = by_cap.setdefault(rec["capability"], {"r5": [], "r15": [], "mrr": []})
            bucket["r5"].append(r5)
            bucket["r15"].append(r15)
            bucket["mrr"].append(rr)

        q = len(records)
        d_r5, d_r15, d_mrr = float(np.mean(r5s)), float(np.mean(r15s)), float(np.mean(mrrs))
        tot_q += q
        sums["r5"] += d_r5 * q
        sums["r15"] += d_r15 * q
        sums["mrr"] += d_mrr * q

        per_domain.append(
            {
                "domain": domain,
                "num_tools": len(tools),
                "num_queries": q,
                "r5": d_r5,
                "r15": d_r15,
                "mrr": d_mrr,
                "by_capability": {
                    cap: {
                        "num_queries": len(v["r5"]),
                        "r5": float(np.mean(v["r5"])),
                        "r15": float(np.mean(v["r15"])),
                        "mrr": float(np.mean(v["mrr"])),
                    }
                    for cap, v in by_cap.items()
                },
            }
        )

    return {
        "per_domain": per_domain,
        "overall": {
            "num_queries": tot_q,
            "r5": sums["r5"] / tot_q if tot_q else 0.0,
            "r15": sums["r15"] / tot_q if tot_q else 0.0,
            "mrr": sums["mrr"] / tot_q if tot_q else 0.0,
        },
    }


def evaluate_baseline(
    model: Any,
    domain_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Evaluate Baseline (Dense Name+Desc) across all cached domains."""
    per_domain: list[dict[str, Any]] = []
    tot_q = 0
    sums = {"r5": 0.0, "r15": 0.0, "mrr": 0.0}

    for domain, (tools, records) in domain_cache.items():
        if not records:
            continue
        texts = [f"{t['name']}: {t['description']}" for t in tools]
        embs = model.encode(texts, convert_to_numpy=True)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs_normed = embs / np.where(norms == 0, 1, norms)

        pinned = [t["name"] for t in tools if t["name"].startswith("query_")]
        cand_idx = [i for i, t in enumerate(tools) if not t["name"].startswith("query_")]
        cand_names = [tools[i]["name"] for i in cand_idx]

        r5s, r15s, mrrs = [], [], []
        by_cap: dict[str, dict[str, list[float]]] = {}

        for rec in records:
            ranked = rank_baseline_dense(
                model, embs_normed, cand_idx, pinned, cand_names, rec["query"]
            )
            r5, r15, rr = score_ranking(ranked, rec["gt_tools"])
            r5s.append(r5)
            r15s.append(r15)
            mrrs.append(rr)

            bucket = by_cap.setdefault(rec["capability"], {"r5": [], "r15": [], "mrr": []})
            bucket["r5"].append(r5)
            bucket["r15"].append(r15)
            bucket["mrr"].append(rr)

        q = len(records)
        d_r5, d_r15, d_mrr = float(np.mean(r5s)), float(np.mean(r15s)), float(np.mean(mrrs))
        tot_q += q
        sums["r5"] += d_r5 * q
        sums["r15"] += d_r15 * q
        sums["mrr"] += d_mrr * q

        per_domain.append(
            {
                "domain": domain,
                "num_tools": len(tools),
                "num_queries": q,
                "r5": d_r5,
                "r15": d_r15,
                "mrr": d_mrr,
                "by_capability": {
                    cap: {
                        "num_queries": len(v["r5"]),
                        "r5": float(np.mean(v["r5"])),
                        "r15": float(np.mean(v["r15"])),
                        "mrr": float(np.mean(v["mrr"])),
                    }
                    for cap, v in by_cap.items()
                },
            }
        )

    return {
        "per_domain": per_domain,
        "overall": {
            "num_queries": tot_q,
            "r5": sums["r5"] / tot_q if tot_q else 0.0,
            "r15": sums["r15"] / tot_q if tot_q else 0.0,
            "mrr": sums["mrr"] / tot_q if tot_q else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline Recall@K and MRR benchmark & bm25_weight sweep."
    )
    parser.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    parser.add_argument("--capabilities", nargs="+", default=DEFAULT_CAPABILITIES)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--model-name", default="all-MiniLM-L6-v2")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    domain_cache = {
        d: (load_domain_tools(d), load_ground_truth_queries(args.data_dir, d, args.capabilities))
        for d in args.domains
    }

    base_sl = ToolShortlister(top_k=15, model_name=args.model_name, rrf_k=args.rrf_k)
    baseline_res = evaluate_baseline(base_sl.model, domain_cache)

    print(f"\n=== bm25_weight Sweep (Multi-Clause Hybrid RRF, rrf_k={args.rrf_k}) ===")
    print(f"{'bm25_weight':>11} | {'Queries':>7} | {'Recall@5':>8} | {'Recall@15':>9} | {'MRR':>8}")
    print("-" * 55)

    sweep_results: dict[float, dict[str, Any]] = {}
    for w in SWEEP_WEIGHTS:
        base_sl.bm25_weight = w
        base_sl.multi_clause = True
        res = evaluate_config(base_sl, domain_cache)
        sweep_results[w] = res
        ov = res["overall"]
        print(
            f"{w:>11.2f} | {ov['num_queries']:>7} | "
            f"{ov['r5']:>8.4f} | {ov['r15']:>9.4f} | {ov['mrr']:>8.4f}"
        )

    best_w = max(
        SWEEP_WEIGHTS,
        key=lambda w: (
            sweep_results[w]["overall"]["r15"],
            sweep_results[w]["overall"]["r5"],
            sweep_results[w]["overall"]["mrr"],
        ),
    )
    print(f"\nOptimal bm25_weight = {best_w}")

    base_sl.bm25_weight = best_w
    base_sl.multi_clause = False
    single_hyb_res = evaluate_config(base_sl, domain_cache)
    multi_hyb_res = sweep_results[best_w]

    print(f"\n=== Baseline vs. Hybrid RRF vs. Multi-Clause Hybrid RRF (bm25_weight={best_w}) ===")
    header = (
        f"{'Domain':<8} | {'Tools':>5} | {'Q':>3} | "
        f"{'Base R@5':>8} | {'Hyb R@5':>8} | {'MC R@5':>8} | "
        f"{'Base R@15':>9} | {'Hyb R@15':>8} | {'MC R@15':>8} | "
        f"{'Base MRR':>8} | {'Hyb MRR':>8} | {'MC MRR':>8}"
    )
    print(header)
    print("-" * len(header))

    for b_row, h_row, m_row in zip(
        baseline_res["per_domain"], single_hyb_res["per_domain"], multi_hyb_res["per_domain"]
    ):
        print(
            f"{b_row['domain']:<8} | {b_row['num_tools']:>5} | {b_row['num_queries']:>3} | "
            f"{b_row['r5']:>8.4f} | {h_row['r5']:>8.4f} | {m_row['r5']:>8.4f} | "
            f"{b_row['r15']:>9.4f} | {h_row['r15']:>8.4f} | {m_row['r15']:>8.4f} | "
            f"{b_row['mrr']:>8.4f} | {h_row['mrr']:>8.4f} | {m_row['mrr']:>8.4f}"
        )

    print("-" * len(header))
    b_ov, h_ov, m_ov = baseline_res["overall"], single_hyb_res["overall"], multi_hyb_res["overall"]
    print(
        f"{'OVERALL':<8} | {'-':>5} | {b_ov['num_queries']:>3} | "
        f"{b_ov['r5']:>8.4f} | {h_ov['r5']:>8.4f} | {m_ov['r5']:>8.4f} | "
        f"{b_ov['r15']:>9.4f} | {h_ov['r15']:>8.4f} | {m_ov['r15']:>8.4f} | "
        f"{b_ov['mrr']:>8.4f} | {h_ov['mrr']:>8.4f} | {m_ov['mrr']:>8.4f}"
    )

    print("\nBreakdown by Capability (Baseline -> Hybrid -> Multi-Clause Hybrid):")
    for b_row, h_row, m_row in zip(
        baseline_res["per_domain"], single_hyb_res["per_domain"], multi_hyb_res["per_domain"]
    ):
        for cap in b_row["by_capability"]:
            bc = b_row["by_capability"][cap]
            hc = h_row["by_capability"][cap]
            mc = m_row["by_capability"][cap]
            print(
                f"  {b_row['domain']} / {cap} (n={bc['num_queries']}): "
                f"R@5 {bc['r5']:.4f} -> {hc['r5']:.4f} -> {mc['r5']:.4f} | "
                f"R@15 {bc['r15']:.4f} -> {hc['r15']:.4f} -> {mc['r15']:.4f} | "
                f"MRR {bc['mrr']:.4f} -> {hc['mrr']:.4f} -> {mc['mrr']:.4f}"
            )


if __name__ == "__main__":
    main()
