"""OpenAI HTTP transport for the agent's research synthesis only."""

import os
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from work_planner.llm import StructuredOutputError
from work_planner.models import ResearchSummary


@dataclass(frozen=True)
class OpenAIResearchHttp:
    model: str
    api_key: str = field(repr=False)
    base_url: str = "https://api.openai.com/v1"

    def invoke(self, messages: list[BaseMessage]) -> ResearchSummary:
        from llm_research.llm_chat import chat_turn

        roles = {"system": "system", "human": "user", "ai": "assistant"}
        name = "ResearchSummary"
        tool = {"type": "function", "function": {
            "name": name, "parameters": ResearchSummary.model_json_schema(),
        }}
        reply = chat_turn(
            f"{self.base_url.rstrip('/')}/chat/completions",
            self.api_key,
            self.model,
            [{"role": roles[msg.type], "content": msg.content} for msg in messages],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": name}},
            name="OpenAI",
            api_key_name="OPENAI_API_KEY",
        )
        calls = reply.get("tool_calls")
        if not isinstance(calls, list) or len(calls) != 1:
            raise StructuredOutputError("Research synthesis expected one ResearchSummary tool call.")
        call = calls[0]
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or function.get("name") != name:
            raise StructuredOutputError("Research synthesis received an unexpected tool call.")
        try:
            return ResearchSummary.model_validate_json(function.get("arguments"))
        except ValidationError:
            raise StructuredOutputError("Research synthesis returned invalid ResearchSummary arguments.") from None


def build_research_http(backend: str, provider: str, model: str) -> OpenAIResearchHttp | None:
    if backend == "langchain":
        return None
    if backend != "requests":
        raise ValueError("RESEARCH_LLM_BACKEND must be langchain or requests.")
    if provider != "openai":
        raise ValueError("RESEARCH_LLM_BACKEND=requests currently requires the OpenAI provider.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for HTTP research synthesis.")
    try:
        from llm_research import llm_chat  # noqa: F401 - validate the optional dependency early
    except ImportError as exc:
        raise RuntimeError("Install requirements-research.txt to enable HTTP research synthesis.") from exc
    return OpenAIResearchHttp(model, api_key, os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1")