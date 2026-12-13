"""
Agent Interface and Implementations

Provides a clean abstraction for agents that can answer questions using tools.

Usage:
    from agent_interface import LangGraphReActAgent, Message

    agent = LangGraphReActAgent(model="claude-3-5-sonnet-20241022")

    # Single question
    response = await agent.run("What is 2+2?", tools=my_tools)

    # Conversation
    messages = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there!"),
        Message(role="user", content="What tools do you have?"),
    ]
    response = await agent.run(messages, tools=my_tools)

Benchmark runner examples:
    python benchmark_runner.py --capability_id 2 --run-agent
    python benchmark_runner.py --capability_id 2 --run-agent --domain hockey
    python benchmark_runner.py --capability_id 2 --run-agent --domain hockey --domain address
    python benchmark_runner.py --capability_id 2 --run-agent --domain hockey --max-samples-per-domain 5
"""
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import create_react_agent

from agents.components.tool_shortlister import ToolShortlister
from agents.llm import create_llm

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class Message:
    """A single message in a conversation."""
    role: str  # "user", "assistant", "system"
    content: str


@dataclass
class AgentResponse:
    """Response from an agent invocation."""
    content: str
    tool_calls: List[dict] = field(default_factory=list)
    messages: List[Message] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    trajectory: List[dict] = field(default_factory=list)  # Full agent trajectory
    all_tools: List[str] = field(default_factory=list)           # All tool names available before shortlisting
    shortlisted_tools: List[str] = field(default_factory=list)  # Tool names after shortlisting (subset of all_tools)


class AgentInterface(ABC):
    """Abstract interface for agents that answer questions using tools."""

    @abstractmethod
    async def run(
        self,
        input: Union[str, List[Message]],
    ) -> AgentResponse:
        """
        Run the agent with the given input.

        Args:
            input: Either a single question string or a list of Messages

        Returns:
            AgentResponse with the final answer and metadata
        """
        pass


class LangGraphReActAgent(AgentInterface):
    """LangGraph ReAct agent with optional handle-based result management and tool shortlisting."""

    _CONCISE_ANSWER_INSTRUCTION = (
        "Once all required tool calls are complete, respond with ONLY the final "
        "entity, list, or number directly without filler preamble."
    )

    def __init__(
        self,
        llm: BaseChatModel,
        tools: List[StructuredTool] | None = None,
        top_k_tools: int = 0,
        initial_data_handle: str | None = None,
        max_iterations: int | None = None,
        dynamic_shortlist: bool = True,
        normalize_answer: bool = True,
        **kwargs,
    ):
        """
        Initialize the LangGraph ReAct agent.

        Args:
            llm: Already-constructed LangChain chat model instance
            tools: List of LangChain StructuredTool objects to use
            top_k_tools: If > 0, shortlist to this many tools per query via
                         semantic similarity. 0 disables shortlisting.
            initial_data_handle: Handle string for the initial dataset (returned
                                  by the MCP server's get_data call). When set,
                                  a system message is injected explaining the
                                  server-side handle system.
            max_iterations: Maximum number of agent loop iterations. Maps to
                            LangGraph's recursion_limit (×2 + 1). None uses
                            LangGraph defaults.
            dynamic_shortlist: If True (default), re-shortlist tools after each
                               ToolMessage using the latest observation.
            normalize_answer: If True (default), instruct concise direct answers
                              and strip common wrapper prefixes from final output.
        """
        self._llm = llm
        self._tools = tools or []
        self._max_iterations = max_iterations
        self._dynamic_shortlist = dynamic_shortlist
        self._normalize_answer_enabled = normalize_answer

        logger.debug(
            "Initializing LangGraphReActAgent: llm=%s, tools=%d, top_k_tools=%d, "
            "initial_data_handle=%s, max_iterations=%s, dynamic_shortlist=%s, normalize_answer=%s",
            type(llm).__name__,
            len(self._tools),
            top_k_tools,
            initial_data_handle,
            max_iterations,
            dynamic_shortlist,
            normalize_answer,
        )

        # Initial data handle and peek (set per-query by the benchmark runner)
        self._initial_data_handle: str | None = initial_data_handle
        self._initial_data_peek: dict | None = None

        # Tool shortlister (optional — only shortlist when limit < available tools)
        self._shortlister = None
        if top_k_tools > 0 and top_k_tools < len(self._tools):
            self._shortlister = ToolShortlister(top_k=top_k_tools)
            self._shortlister.encode_tools(self._tools)
            logger.debug("ToolShortlister enabled with top_k=%d over %d tools", top_k_tools, len(self._tools))
        elif top_k_tools > 0:
            logger.debug("top_k_tools=%d >= tool count=%d; shortlisting disabled", top_k_tools, len(self._tools))

        # Build default agent (used when shortlisting is disabled)
        logger.debug("Building default agent with %d tools", len(self._tools))
        self._agent = self._build_agent(self._tools)

    def _build_policy_guidance(self, additional_instructions:str) -> SystemMessage:
        """Build policy guidance based on additional instructions."""
        content = f"""You are a helpful assistant with access to tools.\n Tool Usage Constraint: {additional_instructions}."""
        return SystemMessage(content=content)
    
    def _build_agent(self, tools):
        """Build a LangGraph ReAct agent for the given tool list."""
        tool_names = [t.name for t in tools]
        logger.debug("_build_agent: building agent with %d tools: %s", len(tools), tool_names)
        return create_react_agent(self._llm, tools)

    def _build_system_message(self) -> str:
        """Build system message explaining the MCP server-side handle system to the LLM."""
        logger.debug("_build_system_message: building system message for handle=%s", self._initial_data_handle)
        initial_data_info = ""
        if self._initial_data_peek:
            try:
                key_details = self._initial_data_peek.get("key_details", [])
                num_records = self._initial_data_peek.get("num_records", "?")
                col_names = [kd["name"] for kd in key_details]
                preview = {kd["name"]: kd["first_3_values"] for kd in key_details[:5]}
                initial_data_info = f"""
- Total records: {num_records}
- Available columns: {col_names}
- Preview of first few rows: {json.dumps(preview, indent=2)}"""
            except (KeyError, TypeError):
                pass

        concise_line = (
            f"\n- {self._CONCISE_ANSWER_INSTRUCTION}"
            if self._normalize_answer_enabled
            else ""
        )
        return f"""
You are a helpful data analysis assistant. Use the available tools and data to answer queries.
Think step by step and provide reasoning for the action that you are planning to take.

IMPORTANT - Tool Result Handles:
- Tool results are returned as compact peeks/handles, not full data. The actual data is stored server-side.
- Data table results look like: {{"handle": "filtered_superhero_1", "num_records": 10, "key_details": [{{"name": "col", "dtype": "int64", "first_3_values": [1, 2, 3]}}]}}
- To use a result in another tool, pass the handle string as the 'data_label' argument
- Example: After filter_data returns {{"handle": "filtered_superhero_1", ...}}
  Call: sort_data(data_label="filtered_superhero_1", key_name="age", ...)
- Always use handles to reference previous results in tool chains
- Make at most a single tool call per iteration. Once you have the information necessary to answer the query, return the answer with no additional tool calls.
- If you receive an error from the tool, reason over why your previous action resulted in that error and make the appropriate fix.{concise_line}

INITIAL DATA:
- The initial dataset for this task is available as handle: "{self._initial_data_handle}"{initial_data_info}
- Start by using this handle in your first tool call
        """

    @staticmethod
    def _extract_observation_summary(content: str, max_chars: int = 200) -> str:
        """Extract key field names/values from a ToolMessage, truncated to <= max_chars."""
        if not content:
            return ""
        text = content.strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                parts = [f"{k}: {v}" for k, v in parsed.items()]
                summary = ", ".join(parts)
            elif isinstance(parsed, list):
                summary = ", ".join(str(x) for x in parsed[:5])
            else:
                summary = str(parsed)
        except (json.JSONDecodeError, TypeError):
            summary = " ".join(text.split())

        if len(summary) > max_chars:
            return summary[:max_chars].rstrip()
        return summary

    @staticmethod
    def _normalize_answer(text: str) -> str:
        """Strip common filler preambles and trailing periods while preserving JSON/lists."""
        if not text:
            return text
        cleaned = text.strip()

        # Preserve valid JSON structures (lists, dicts, numbers, booleans)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, (list, dict)):
                return cleaned
        except (json.JSONDecodeError, TypeError):
            pass

        prefix_pattern = re.compile(
            r"^(?:the\s+(?:final\s+)?(?:answer|result)\s+is\s*:?\s+|"
            r"(?:final\s+)?answer\s*:\s+|"
            r"result\s*:\s+)",
            re.IGNORECASE,
        )
        cleaned = prefix_pattern.sub("", cleaned).strip()

        # Re-check JSON after stripping prefix (e.g. 'The answer is ["a", "b"]')
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, (list, dict)):
                return cleaned
        except (json.JSONDecodeError, TypeError):
            pass

        # Strip a single trailing period on single-line scalar/entity answers
        if "\n" not in cleaned and cleaned.endswith(".") and not cleaned.endswith(".."):
            candidate = cleaned[:-1].strip()
            if len(candidate.split()) <= 8:
                cleaned = candidate

        return cleaned

    async def _run_dynamic_react(
        self,
        lc_messages: list,
        query: str,
        initial_tools: List[StructuredTool],
    ) -> tuple[dict, List[str]]:
        """Run a step-by-step ReAct loop that dynamically re-shortlists tools after observations."""
        messages = list(lc_messages)
        current_tools = list(initial_tools)
        full_tool_map = {t.name: t for t in self._tools}
        invoked_names: set[str] = set()
        seen_shortlisted: dict[str, None] = {t.name: None for t in current_tools}

        max_steps = self._max_iterations if self._max_iterations is not None else 25

        for _ in range(max_steps):
            bound_llm = self._llm.bind_tools(current_tools) if current_tools else self._llm
            ai_msg = await bound_llm.ainvoke(messages)
            messages.append(ai_msg)

            tool_calls_req = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls_req:
                break

            latest_obs = ""
            for tc in tool_calls_req:
                tc_name = tc.get("name", "")
                tc_args = tc.get("args", {})
                tc_id = tc.get("id", "") or tc.get("tool_call_id", "")
                invoked_names.add(tc_name)

                tool_obj = full_tool_map.get(tc_name)
                if tool_obj is None:
                    obs_str = f"Error: Tool '{tc_name}' not found."
                else:
                    try:
                        res = await tool_obj.ainvoke(tc_args)
                        obs_str = str(res)
                    except Exception as e:
                        obs_str = f"Error: {e}"

                latest_obs = obs_str
                messages.append(
                    ToolMessage(content=obs_str, tool_call_id=tc_id, name=tc_name)
                )

            obs_summary = self._extract_observation_summary(latest_obs, max_chars=200)
            hop_query = f"{query} | {obs_summary}" if obs_summary else query
            re_shortlisted = self._shortlister.shortlist(hop_query, self._tools)

            # Union re-shortlisted tools with already-invoked tools in this turn
            merged: list[StructuredTool] = []
            merged_names: set[str] = set()
            for t in re_shortlisted:
                if t.name not in merged_names:
                    merged.append(t)
                    merged_names.add(t.name)
            for name in invoked_names:
                if name not in merged_names and name in full_tool_map:
                    merged.append(full_tool_map[name])
                    merged_names.add(name)

            current_tools = merged
            for t in current_tools:
                seen_shortlisted.setdefault(t.name, None)

        return {"messages": messages}, list(seen_shortlisted.keys())

    def _messages_to_langchain(self, messages: List[Message]) -> list:
        """Convert Message objects to LangChain message objects."""
        logger.debug("_messages_to_langchain: converting %d messages", len(messages))
        lc_messages = []
        for m in messages:
            if m.role == "user":
                lc_messages.append(HumanMessage(content=m.content))
            elif m.role == "assistant":
                lc_messages.append(AIMessage(content=m.content))
            elif m.role == "system":
                lc_messages.append(SystemMessage(content=m.content))
            elif m.role == "tool_call":
                lc_messages.append(ToolMessage(content=m.content))                
        return lc_messages

    def _parse_json_tool_call(self, content: str) -> dict | None:
        """Try to parse a JSON tool call from text output (for models that don't use tool calling API)."""
        if not content:
            return None

        # Try to extract JSON from markdown code blocks or raw JSON
        patterns = [
            r'```json\s*(.*?)\s*```',  # ```json ... ```
            r'```\s*(.*?)\s*```',       # ``` ... ```
            r'(\{[^{}]*"name"[^{}]*"arguments"[^{}]*\})',  # raw JSON with name/arguments
        ]

        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL) 
            if match:
                try:
                    data = json.loads(match.group(1))
                    if "name" in data and "arguments" in data:
                        return data
                except json.JSONDecodeError:
                    continue

        # Try parsing the whole content as JSON
        try:
            data = json.loads(content.strip())
            if "name" in data and "arguments" in data:
                return data
        except json.JSONDecodeError:
            pass

        return None

    async def run(
        self,
        input: Union[str, List[Message]],
        additional_instructions: str = None,
    ) -> AgentResponse:
        """Run the ReAct agent with given input."""
        query_preview = input if isinstance(input, str) else next(
            (m.content for m in reversed(input) if m.role == "user"), ""
        )
        logger.debug("run: starting agent run, query_preview=%.200s", query_preview)

        # Determine active tools (shortlisted or full set)
        query = query_preview
        use_dynamic = bool(self._shortlister and self._dynamic_shortlist)
        if self._shortlister:
            active_tools = self._shortlister.shortlist(query, self._tools)
            logger.debug("run: shortlisted to %d tools: %s", len(active_tools), [t.name for t in active_tools])
            agent = None if use_dynamic else self._build_agent(active_tools)
        else:
            active_tools = self._tools
            agent = self._agent
            logger.debug("run: using all %d tools (shortlisting disabled)", len(active_tools))

        all_tool_names = [t.name for t in self._tools]
        active_tool_names = [t.name for t in active_tools]

        # Build tool map for fallback manual execution
        tool_map = {t.name: t for t in active_tools}

        # Convert input to LangChain messages
        lc_messages=[]
        if isinstance(input, str):
            lc_messages.append(HumanMessage(content=input))
        else:
            if (additional_instructions) and (additional_instructions not in [""," "]):
                lc_messages.append(self._build_policy_guidance(additional_instructions=additional_instructions))
            lc_messages.extend(self._messages_to_langchain(input))

        # Inject system message when using server-side handle system or concise answer normalization
        has_system = any(m.__class__.__name__ == "SystemMessage" for m in lc_messages)
        if self._initial_data_handle is not None:
            if not has_system:
                logger.debug("run: injecting handle-system system message")
                lc_messages = [SystemMessage(content=self._build_system_message())] + lc_messages
        elif self._normalize_answer_enabled and not has_system:
            lc_messages = [SystemMessage(content=self._CONCISE_ANSWER_INSTRUCTION)] + lc_messages

        # Build invocation config
        config: RunnableConfig | None = None
        if self._max_iterations is not None:
            config = RunnableConfig(recursion_limit=self._max_iterations * 2 + 1)
            logger.debug("run: recursion_limit=%d (max_iterations=%d)", self._max_iterations * 2 + 1, self._max_iterations)

        # Run the agent
        logger.debug("run: invoking agent (dynamic=%s) with %d input messages", use_dynamic, len(lc_messages))
        if use_dynamic:
            result, active_tool_names = await self._run_dynamic_react(
                lc_messages, query, active_tools
            )
        else:
            result = await agent.ainvoke({"messages": lc_messages}, config=config)
        logger.debug("run: agent invocation complete, result message count=%d", len(result.get("messages", [])))
        # Extract results
        response_messages = []
        tool_calls = []
        final_content = ""
        trajectory = []

        tool_call_args = {}  # Map tool_call_id → {name, args}

        if result and "messages" in result:
            for msg in result["messages"]:
                msg_class = msg.__class__.__name__

                trajectory_entry = {
                    "type": msg_class,
                    "content": getattr(msg, "content", ""),
                }

                if msg_class == "HumanMessage":
                    response_messages.append(Message(role="user", content=msg.content))
                    trajectory.append(trajectory_entry)

                elif msg_class == "AIMessage":
                    if msg.content:
                        final_content = msg.content
                    response_messages.append(Message(
                        role="assistant",
                        content=msg.content or msg.additional_kwargs.get("reasoning")
                        ))

                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        if msg.additional_kwargs.get("reasoning"):
                            trajectory_entry["reasoning"] = msg.additional_kwargs.get("reasoning")
                        trajectory_entry["tool_calls"] = []
                        for tc in msg.tool_calls:
                            tc_id = tc.get("id", "") or tc.get("tool_call_id", "")
                            tool_call_args[tc_id] = {
                                "name": tc.get("name", "unknown"),
                                "args": tc.get("args", {}),
                            }
                            trajectory_entry["tool_calls"].append({
                                "id": tc_id,
                                "name": tc.get("name", "unknown"),
                                "args": tc.get("args", {}),
                            })
                    trajectory.append(trajectory_entry)

                elif msg_class == "ToolMessage":
                    tool_call_id = getattr(msg, "tool_call_id", "")
                    tool_info = tool_call_args.get(tool_call_id, {})
                    tool_name = getattr(msg, "name", None) or tool_info.get("name", "unknown")
                    tool_calls.append({
                        "tool_name": tool_name,
                        "arguments": tool_info.get("args", {}),
                        "result": msg.content,
                    })
                    trajectory_entry["tool_name"] = tool_name
                    trajectory_entry["tool_call_id"] = tool_call_id
                    trajectory_entry["result"] = msg.content
                    trajectory.append(trajectory_entry)

                elif msg_class == "SystemMessage":
                    trajectory.append(trajectory_entry)

        logger.debug(
            "run: extracted %d tool calls, final_content length=%d",
            len(tool_calls),
            len(final_content),
        )

        # FALLBACK: If no tool calls captured but final_content looks like a JSON tool call,
        # manually parse and execute it (for models that output tool calls as text)
        if not tool_calls and final_content and self._initial_data_handle is None:
            parsed_call = self._parse_json_tool_call(final_content)
            if parsed_call:
                tool_name = parsed_call.get("name", "")
                tool_args = parsed_call.get("arguments", {})
                logger.debug("run: [FALLBACK] detected text tool call: %s(%s)", tool_name, tool_args)

                if tool_name in tool_map:
                    try:
                        tool_result = await tool_map[tool_name].ainvoke(tool_args)
                        tool_result_str = str(tool_result)
                        logger.debug("run: [FALLBACK] tool result: %.200s", tool_result_str)
                        tool_calls.append({
                            "tool_name": tool_name,
                            "arguments": tool_args,
                            "result": tool_result_str,
                        })
                        final_content = tool_result_str
                    except Exception as e:
                        logger.warning("run: [FALLBACK] tool error for %s: %s", tool_name, e)
                        tool_calls.append({
                            "tool_name": tool_name,
                            "arguments": tool_args,
                            "result": f"Error: {e}",
                        })
                else:
                    logger.warning("run: [FALLBACK] tool '%s' not found in available tools", tool_name)

        if self._normalize_answer_enabled and final_content:
            final_content = self._normalize_answer(final_content)

        logger.debug("run: returning AgentResponse with %d tool calls", len(tool_calls))
        return AgentResponse(
            content=final_content,
            tool_calls=tool_calls,
            messages=response_messages,
            metadata={},
            trajectory=trajectory,
            all_tools=all_tool_names,
            shortlisted_tools=active_tool_names,
        )

    def restart(self):
        """Clear per-query state between queries."""
        logger.debug("restart: clearing initial data handle and peek")
        self._initial_data_handle = None
        self._initial_data_peek = None


def create_agent(
    provider: str = "anthropic",
    model: str | None = None,
    tools: List[StructuredTool] | None = None,
    **kwargs,
) -> AgentInterface:
    """
    Factory function to create an agent.

    Args:
        provider: "anthropic", "openai", "ollama", "watsonx", or "rits"
        model: Model name (defaults based on provider)
        **kwargs: Additional arguments forwarded to create_llm()
                  e.g. api_key, project_id, space_id, ollama_base_url

    Returns:
        AgentInterface implementation
    """
    default_models = {
        "anthropic": "claude-3-5-sonnet-20241022",
        "openai": "gpt-4.1",
        "ollama": "llama3.1:8b",
        "watsonx": "openai/gpt-oss-120b",
        "rits": "llama-3-3-70b-instruct",
    }

    resolved_model = model or default_models.get(provider, "")
    llm = create_llm(provider=provider, model=resolved_model, **kwargs)
    return LangGraphReActAgent(llm=llm, tools=tools)
