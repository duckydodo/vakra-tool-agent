#!/usr/bin/env python3
"""Container-free local smoke test for VAKRA using in-process FastAPI + MCP stdio."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.agent_interface import LangGraphReActAgent
from agents.llm import create_llm
from agents.mcp_tool_wrapper import MCPToolWrapper


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_fastapi_server(domain: str, db_path: Path, port: int) -> subprocess.Popen:
    """Start a local uvicorn FastAPI server for *domain* against *db_path*."""
    code = (
        "import importlib, sqlite3, uvicorn\n"
        "from fastapi import FastAPI\n"
        f"mod = importlib.import_module('environment.m3.rest.server.{domain}')\n"
        f"mod.conn = sqlite3.connect({str(db_path)!r}, check_same_thread=False)\n"
        "mod.cursor = mod.conn.cursor()\n"
        "app = FastAPI()\n"
        "app.include_router(mod.app)\n"
        f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='warning')\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    url = f"http://127.0.0.1:{port}/openapi.json"
    deadline = time.time() + 20.0
    with httpx.Client(trust_env=False, timeout=1.0) as client:
        while time.time() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"FastAPI server exited early: {stderr}")
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(0.25)

    proc.terminate()
    raise TimeoutError(f"Timed out waiting for FastAPI server at {url}")


async def _run_smoke(
    domain: str,
    input_path: Path,
    output_path: Path,
    fastapi_url: str,
    max_samples: int,
    top_k_tools: int,
) -> list[dict[str, Any]]:
    raw_items = json.loads(input_path.read_text(encoding="utf-8"))[:max_samples]

    model_name = os.getenv("MODEL_NAME", "openrouter/free")
    llm = create_llm(provider="openai", model=model_name)

    mcp_env = dict(os.environ)
    mcp_env["FASTAPI_BASE_URL"] = fastapi_url
    mcp_env["MCP_DOMAIN"] = domain
    mcp_env["MCP_SERVER_NAME"] = f"{domain}-local-mcp"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "environment.m3.rest.mcp_server"],
        env=mcp_env,
        cwd=str(REPO_ROOT),
    )

    records: list[dict[str, Any]] = []
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            wrapper = MCPToolWrapper(session=session, cache_tools=True)
            tools = await wrapper.get_tools()

            agent = LangGraphReActAgent(
                llm=llm,
                tools=tools,
                top_k_tools=top_k_tools,
                dynamic_shortlist=True,
                normalize_answer=True,
                max_iterations=8,
            )

            for item in raw_items:
                turns = item.get("dialogue", {}).get("turns", [])
                turn_id = turns[-1].get("turn_id", 0) if turns else 0
                query = turns[-1]["query"] if turns else ""
                t0 = time.perf_counter()
                status = "success"
                error = ""
                answer = ""
                formatted_calls: list[dict[str, Any]] = []

                try:
                    resp = await agent.run(query)
                    answer = resp.content or ""
                    formatted_calls = [
                        {
                            "name": tc.get("tool_name", ""),
                            "arguments": tc.get("arguments", {}) or {},
                        }
                        for tc in resp.tool_calls
                    ]
                except Exception as exc:
                    status = "error"
                    error = str(exc)

                duration_s = round(time.perf_counter() - t0, 3)
                records.append(
                    {
                        "uuid": item.get("uuid", ""),
                        "domain": domain,
                        "status": status,
                        "error": error,
                        "duration_s": duration_s,
                        "output": [
                            {
                                "turn_id": turn_id,
                                "query": query,
                                "answer": answer,
                                "sequence": {"tool_call": formatted_calls},
                            }
                        ],
                    }
                )
                agent.restart()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    parser = argparse.ArgumentParser(
        description="Run container-free local smoke test via in-process FastAPI + MCP stdio."
    )
    parser.add_argument("--domain", default="cars")
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument("--top-k-tools", type=int, default=15)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "local_smoke_cars",
    )
    args = parser.parse_args()

    db_path = REPO_ROOT / "data" / "databases" / args.domain / f"{args.domain}.sqlite"
    input_path = (
        REPO_ROOT
        / "data"
        / "train"
        / "capability_3_multihop_reasoning"
        / "input"
        / f"{args.domain}.json"
    )
    output_path = args.output_dir / f"{args.domain}.json"

    port = _find_free_port()
    proc = _start_fastapi_server(args.domain, db_path, port)
    try:
        records = asyncio.run(
            _run_smoke(
                domain=args.domain,
                input_path=input_path,
                output_path=output_path,
                fastapi_url=f"http://127.0.0.1:{port}",
                max_samples=args.max_samples,
                top_k_tools=args.top_k_tools,
            )
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(f"\nSaved {len(records)} predictions to {output_path}")
    for idx, rec in enumerate(records):
        turn = rec["output"][0]
        print(f"\n--- Sample {idx} ({rec['status']}, {rec['duration_s']}s) ---")
        print(f"Query:  {turn['query']}")
        print(f"Answer: {turn['answer']}")
        print(f"Tool calls: {json.dumps(turn['sequence']['tool_call'])}")
        if rec["error"]:
            print(f"Error:  {rec['error']}")

    val_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "validate_output.py"), str(args.output_dir)],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if val_proc.returncode != 0:
        sys.exit(val_proc.returncode)


if __name__ == "__main__":
    main()
