"""Offline unit tests for dynamic multi-hop re-shortlisting and answer normalization."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.agent_interface import LangGraphReActAgent


class _EmptyInput(BaseModel):
    query: str = Field(default="", description="Optional filter")


class _PlayerInput(BaseModel):
    player_id: str = Field(..., description="Hockey player identifier")


class _TeamIdInput(BaseModel):
    team_id: str = Field(..., description="Unique team_id returned from player lookup")


class _MockBoundLLM(Runnable):
    def __init__(self, parent: "_MockMultiHopLLM", bound_tools: list[StructuredTool]):
        self._parent = parent
        self._bound_tools = bound_tools

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return asyncio.run(self.ainvoke(input, config=config, **kwargs))

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self._parent.step_bound_tools.append([t.name for t in self._bound_tools])
        step = self._parent.call_count
        self._parent.call_count += 1

        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "lookup_player_team",
                        "args": {"player_id": "roypa01"},
                    }
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "get_by_team_id_mtl_roster",
                        "args": {"team_id": "MTL"},
                    }
                ],
            )
        return AIMessage(content="The answer is Jacques Demers.")


class _MockMultiHopLLM:
    """Minimal mock chat model supporting bind_tools() and async ainvoke()."""

    def __init__(self) -> None:
        self.call_count = 0
        self.step_bound_tools: list[list[str]] = []

    def bind_tools(self, tools: list[StructuredTool], **kwargs: Any) -> _MockBoundLLM:
        return _MockBoundLLM(self, tools)


def _build_mock_catalog() -> list[StructuredTool]:
    distractors = [
        ("get_arena_capacity", "Retrieve arena seating capacity by city."),
        ("get_jersey_colors", "Retrieve home and away jersey colors."),
        ("get_draft_round_stats", "Retrieve draft round summary statistics."),
        ("get_ticket_revenue", "Retrieve annual ticket sales revenue."),
        ("get_penalty_box_dimensions", "Retrieve rink penalty box dimensions."),
        ("get_broadcast_networks", "Retrieve television broadcast partners."),
        ("get_mascot_history", "Retrieve franchise mascot biography."),
        ("get_skate_sharpening_logs", "Retrieve equipment maintenance logs."),
        ("get_ice_temperature", "Retrieve rink ice surface temperature."),
        ("get_referee_assignments", "Retrieve game referee assignments."),
    ]
    tools = [
        StructuredTool.from_function(
            func=lambda query="": "ok",
            name=name,
            description=desc,
            args_schema=_EmptyInput,
        )
        for name, desc in distractors
    ]
    tools.append(
        StructuredTool.from_function(
            func=lambda player_id: json.dumps({"team_id": "MTL"}),
            name="lookup_player_team",
            description="Find the hockey team for a given player_id such as roypa01.",
            args_schema=_PlayerInput,
        )
    )
    tools.append(
        StructuredTool.from_function(
            func=lambda team_id: json.dumps({"head_coach": "Jacques Demers"}),
            name="get_by_team_id_mtl_roster",
            description="Given team_id MTL, return team_id roster and head coach.",
            args_schema=_TeamIdInput,
        )
    )
    return tools


def test_dynamic_multihop_reshortlisting_surfaces_hop2_tool() -> None:
    """Verify Hop-1 ToolMessage observation triggers re-shortlisting for Hop-2."""
    tools = _build_mock_catalog()
    llm = _MockMultiHopLLM()
    agent = LangGraphReActAgent(
        llm=llm,
        tools=tools,
        top_k_tools=3,
        dynamic_shortlist=True,
        normalize_answer=True,
    )

    resp = asyncio.run(agent.run("Find the hockey player roypa01"))

    assert len(llm.step_bound_tools) == 3
    # Hop 1 tool was invoked and returned {"team_id": "MTL"}
    assert resp.tool_calls[0]["tool_name"] == "lookup_player_team"
    # Hop 2 active toolset includes both the team_id-specific tool and Hop-1 tool
    assert "get_by_team_id_mtl_roster" in llm.step_bound_tools[1]
    assert "lookup_player_team" in llm.step_bound_tools[1]
    assert resp.tool_calls[1]["tool_name"] == "get_by_team_id_mtl_roster"
    # Answer normalization stripped "The answer is " and trailing "."
    assert resp.content == "Jacques Demers"


def test_answer_normalization_preserves_structured_outputs() -> None:
    """Verify scalar cleanup and preservation of valid JSON lists/dicts."""
    norm = LangGraphReActAgent._normalize_answer

    assert norm("The answer is 42.") == "42"
    assert norm("Final answer: Montreal Canadiens.") == "Montreal Canadiens"
    assert norm("Result: 3.14") == "3.14"
    assert norm('["Charles", "Bob"]') == '["Charles", "Bob"]'
    assert norm('The answer is ["Charles", "Bob"]') == '["Charles", "Bob"]'
    assert norm('{"team_id": "MTL"}') == '{"team_id": "MTL"}'
