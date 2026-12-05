from typing import Any

import pytest

from work_planner.llm import StructuredOutputError
from work_planner.models import ResearchSummary
from work_planner.nodes import research_node
from work_planner.research_http import OpenAIResearchHttp, build_research_http


@pytest.mark.parametrize("arguments", ['{"recommended_approach":"Use the evidence"}', '{}', '{'])
def test_http_research_validates_provider_output(monkeypatch, arguments):
    transport = pytest.importorskip("llm_research.common")
    bodies: list[dict[str, Any]] = []

    def post_json(url, *, body, **kwargs):
        assert url.endswith("/chat/completions")
        bodies.append(body)
        return {"choices": [{"message": {"tool_calls": [{"function": {
            "name": "ResearchSummary", "arguments": arguments,
        }}]}}]}

    class Search:
        def invoke(self, query):
            assert query == "Follow-up query"
            return {"results": [{"url": "https://example.com/new", "content": "New evidence"}]}

    monkeypatch.setattr(transport, "post_json", post_json)

    def synthesize():
        return research_node(
            {"brief": "Test brief", "research_requests": ["Follow-up query"], "research_calls": 1},
            model=None, provider="openai", search_client=Search(), max_search_results=5,
            skip_research=False, max_retries=3,
            research_http=OpenAIResearchHttp("test-model", "test-key"),
        )

    if arguments.startswith('{"'):
        result = synthesize()
        assert result["research"] == ResearchSummary(recommended_approach="Use the evidence")
        assert result["research_calls"] == 2
        assert result["sources"][0].url == "https://example.com/new"
    else:
        with pytest.raises(StructuredOutputError, match="invalid ResearchSummary"):
            synthesize()
    assert len(bodies) == 1
    assert bodies[0]["tool_choice"]["function"]["name"] == "ResearchSummary"
    assert any("New evidence" in message["content"] for message in bodies[0]["messages"])


def test_explicit_http_rejects_other_providers():
    assert build_research_http("langchain", "deepseek", "test-model") is None
    with pytest.raises(ValueError, match="requires the OpenAI provider"):
        build_research_http("requests", "deepseek", "test-model")