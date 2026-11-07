"""Tests for domain profiles and the shared prompt templates."""

from __future__ import annotations

import pytest

from agent import build_parser
from work_planner import nodes as nodes_module
from work_planner.config import (
    DEFAULT_MAX_SUBTASKS,
    TARGET_IMPLEMENTATION_PROMPT_CHARS,
)
from work_planner.domains import DEFAULT_DOMAIN, DOMAIN_KEYS, DOMAINS, get_domain
from work_planner.graph import run_agent
from work_planner.models import ImplementationPlan, Source, SubTask, WorkflowState
from work_planner.nodes import planner_node
from work_planner.output import build_document, render_markdown
from work_planner.prompts import (
    CRITIC_PROMPT,
    PLANNER_PROMPT,
    PLANNER_REVISION_PROMPT,
    PLANNER_REVISION_SYSTEM_PROMPT,
    RESEARCH_PROMPT,
    RESEARCH_SYSTEM_PROMPT,
    build_prompts,
    prompts_for,
)
from work_planner.research import format_research_status, format_source_list

EXPECTED_DOMAINS = ("software", "ai", "finance", "cybersecurity")


def make_plan() -> ImplementationPlan:
    return ImplementationPlan(
        summary="A plan",
        subtasks=[
            SubTask(
                id="T1",
                title="Task T1",
                description="Do the first thing",
                implementation_prompt="Do the first thing with these constraints.",
                files=["notes.md"],
                acceptance_criteria=["The first thing is done"],
                verification="pytest",
            )
        ],
        definition_of_done=["Everything works"],
    )


def test_domain_registry_contains_the_supported_areas() -> None:
    assert DOMAIN_KEYS == EXPECTED_DOMAINS
    assert DEFAULT_DOMAIN == "software"
    assert set(DOMAINS) == set(EXPECTED_DOMAINS)


@pytest.mark.parametrize("domain", EXPECTED_DOMAINS)
def test_shared_templates_keep_the_same_input_variables(domain: str) -> None:
    prompts = prompts_for(domain)

    assert set(prompts.research.input_variables) == {
        "brief",
        "research_questions",
        "previous_research",
        "research_data",
        "research_error",
    }
    assert set(prompts.planner.input_variables) == {
        "brief",
        "research",
        "sources",
        "research_status",
        "human_answers",
        "current_plan",
        "critique",
    }
    assert set(prompts.planner_revision.input_variables) == set(
        prompts.planner.input_variables
    )
    assert set(prompts.critic.input_variables) == {
        "brief",
        "review_context",
        "research",
        "sources",
        "research_status",
        "plan",
        "previous_critique",
    }


@pytest.mark.parametrize("domain", EXPECTED_DOMAINS)
def test_each_domain_fills_the_shared_template_without_leftovers(domain: str) -> None:
    prompts = prompts_for(domain)
    profile = DOMAINS[domain]

    assert profile.research_role in prompts.research_system_prompt
    assert profile.planner_role in prompts.planner_system_prompt
    assert profile.critic_role in prompts.critic_system_prompt
    for system_prompt in (
        prompts.research_system_prompt,
        prompts.planner_system_prompt,
        prompts.planner_revision_system_prompt,
        prompts.critic_system_prompt,
    ):
        assert "$" not in system_prompt
        assert "{brief}" not in system_prompt


def test_domain_specific_rules_are_rendered() -> None:
    assert (
        "personalized financial advice"
        in prompts_for("finance").planner_system_prompt
    )
    assert (
        "explicitly authorized scope"
        in prompts_for("cybersecurity").planner_system_prompt
    )
    assert "offline evaluations" in prompts_for("ai").planner_system_prompt
    assert "automated tests" in prompts_for("software").planner_system_prompt


def test_planner_prompt_asks_for_follow_up_research_only_when_needed() -> None:
    planner_prompt = prompts_for(DEFAULT_DOMAIN).planner_system_prompt

    assert "research_requests" in planner_prompt
    assert "missing from the research summary" in planner_prompt
    assert "research budget remains" in planner_prompt


def test_planner_prompt_states_the_size_policy() -> None:
    planner_prompt = prompts_for(DEFAULT_DOMAIN).planner_system_prompt

    assert "Size policy:" in planner_prompt
    assert f"at most {DEFAULT_MAX_SUBTASKS} subtasks" in planner_prompt
    assert f"about {TARGET_IMPLEMENTATION_PROMPT_CHARS:,} characters" in planner_prompt
    # The plan schema has no ``suggestions`` field, so the prompt must not ask
    # the planner to fill one.
    assert "suggestions" not in planner_prompt


def test_revision_prompt_describes_patch_mode() -> None:
    prompts = prompts_for(DEFAULT_DOMAIN)

    assert "Revision mode:" in prompts.planner_revision_system_prompt
    assert "upsert_subtasks" in prompts.planner_revision_system_prompt
    assert "remove_subtasks" in prompts.planner_revision_system_prompt
    assert "Revision mode:" not in prompts.planner_system_prompt


def test_critic_prompt_checks_sizing_and_previous_reviews() -> None:
    critic_prompt = prompts_for(DEFAULT_DOMAIN).critic_system_prompt

    assert "complexity matches the described scope" in critic_prompt
    assert f"at most {DEFAULT_MAX_SUBTASKS} subtasks" in critic_prompt
    assert "open_questions" in critic_prompt
    assert "previous review" in critic_prompt
    assert "stylistic preferences" in critic_prompt


def test_planner_prompt_separates_the_plan_level_sections() -> None:
    planner_prompt = prompts_for(DEFAULT_DOMAIN).planner_system_prompt

    assert "Top-level fields" in planner_prompt
    assert "no subtask-by-subtask recap" in planner_prompt
    assert "definition_of_done: a bullet list" in planner_prompt
    assert "no per-subtask acceptance criteria" in planner_prompt


def test_critic_prompt_rejects_repeated_sections() -> None:
    critic_prompt = prompts_for(DEFAULT_DOMAIN).critic_system_prompt

    assert "no repeated content between summary" in critic_prompt
    assert "one observable condition per bullet" in critic_prompt


def test_source_list_is_numbered_and_bounded() -> None:
    sources = [
        Source(title="Alpha", url="https://example.com/a", snippet="A" * 100),
        Source(title="", url="https://example.com/b", snippet="B"),
    ]

    rendered = format_source_list(sources)

    assert rendered.splitlines() == [
        "[S1] Alpha (https://example.com/a)",
        "[S2] https://example.com/b (https://example.com/b)",
    ]
    assert "(no sources were collected)" == format_source_list([])


def test_source_list_reports_omitted_entries() -> None:
    sources = [
        Source(title=f"S{index}", url=f"https://e/{index}") for index in range(5)
    ]

    rendered = format_source_list(sources, max_sources=2)

    assert "[S1] S0" in rendered
    assert "[S2] S1" in rendered
    assert "3 more source(s) omitted" in rendered


def test_research_status_reports_limitations_and_budget() -> None:
    available = format_research_status(None, research_calls=1, max_research_calls=2)
    exhausted = format_research_status(
        "Web search failed: timeout", research_calls=2, max_research_calls=2
    )

    assert available == (
        "no research limitation was reported; follow-up research remaining: 1 of 2"
    )
    assert "limitation: Web search failed: timeout" in exhausted
    assert "budget exhausted (2 of 2)" in exhausted
    assert "do not request more research" in exhausted


def test_research_prompt_accepts_follow_up_context() -> None:
    messages = prompts_for(DEFAULT_DOMAIN).research.format_messages(
        brief="Add rate limiting",
        research_questions="- What is the current guidance?",
        previous_research='{"recommended_approach": "Token buckets"}',
        research_data="new snippet",
        research_error="none",
    )

    rendered = "\n".join(str(message.content) for message in messages)
    assert "What is the current guidance?" in rendered
    assert "Token buckets" in rendered
    assert "new snippet" in rendered


def test_domains_produce_distinct_prompts() -> None:
    system_prompts = {
        domain: prompts_for(domain).research_system_prompt
        for domain in EXPECTED_DOMAINS
    }

    assert len(set(system_prompts.values())) == len(EXPECTED_DOMAINS)


def test_prompts_are_cached_and_domain_lookup_is_case_insensitive() -> None:
    assert build_prompts("finance") is build_prompts("finance")
    assert (
        prompts_for("Finance").planner_system_prompt
        == prompts_for("finance").planner_system_prompt
    )


def test_prompts_can_force_an_explicit_output_language() -> None:
    prompts = prompts_for(DEFAULT_DOMAIN, "en")

    for system_prompt in (
        prompts.research_system_prompt,
        prompts.planner_system_prompt,
        prompts.planner_revision_system_prompt,
        prompts.critic_system_prompt,
    ):
        assert "Write the entire response in English (en)" in system_prompt
        assert "same language as the brief" not in system_prompt


def test_default_prompts_keep_the_auto_language_rule() -> None:
    assert (
        "Write in the same language as the brief"
        in prompts_for(DEFAULT_DOMAIN).planner_system_prompt
    )


def test_prompts_are_cached_per_language() -> None:
    assert build_prompts("software", "en") is build_prompts("software", "en")
    assert build_prompts("software", "en") is not build_prompts("software", "pl")


def test_cli_exposes_the_language_choice() -> None:
    parser = build_parser()

    assert parser.parse_args(["Do something"]).lang is None
    assert parser.parse_args(["Do something", "--lang", "pl"]).lang == "pl"


def test_unknown_domains_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported domain"):
        get_domain("medicine")
    with pytest.raises(ValueError, match="Unsupported domain"):
        prompts_for("medicine")
    with pytest.raises(ValueError, match="Unsupported domain"):
        run_agent("Do something", model=object(), domain="medicine")  # type: ignore[arg-type]


def test_default_prompt_constants_stay_on_the_software_domain() -> None:
    software = prompts_for(DEFAULT_DOMAIN)
    messages = software.research.format_messages(
        brief="Add caching",
        research_questions="(none; initial research)",
        previous_research="(no research summary)",
        research_data="snippet",
        research_error="none",
    )

    assert RESEARCH_SYSTEM_PROMPT == software.research_system_prompt
    assert RESEARCH_PROMPT.format_messages(
        brief="Add caching",
        research_questions="(none; initial research)",
        previous_research="(no research summary)",
        research_data="snippet",
        research_error="none",
    ) == messages
    assert PLANNER_PROMPT.input_variables == software.planner.input_variables
    assert (
        PLANNER_REVISION_SYSTEM_PROMPT
        == software.planner_revision_system_prompt
    )
    assert (
        PLANNER_REVISION_PROMPT.input_variables
        == software.planner_revision.input_variables
    )
    assert CRITIC_PROMPT.input_variables == software.critic.input_variables


@pytest.mark.parametrize(
    ("domain", "expected_role"),
    [
        ("finance", "senior investment analyst"),
        ("cybersecurity", "senior security architect"),
        (None, "senior software architect"),
    ],
)
def test_planner_node_uses_the_domain_from_state(
    monkeypatch: pytest.MonkeyPatch,
    domain: str | None,
    expected_role: str,
) -> None:
    captured: dict[str, str] = {}

    def fake_invoke_structured(
        model: object,
        schema: type[ImplementationPlan],
        provider: str,
        messages: object,
        label: str,
        max_retries: int,
    ) -> ImplementationPlan:
        captured["system"] = messages[0].content  # type: ignore[index]
        return make_plan()

    monkeypatch.setattr(nodes_module, "invoke_structured", fake_invoke_structured)

    state: WorkflowState = {"brief": "Do the work", "plan": None, "critique": None}
    if domain is not None:
        state["domain"] = domain

    planner_node(state, model=object(), provider="openai", max_retries=1)  # type: ignore[arg-type]

    assert expected_role in captured["system"]


def test_planner_node_uses_the_language_from_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    def fake_invoke_structured(
        model: object,
        schema: type[ImplementationPlan],
        provider: str,
        messages: object,
        label: str,
        max_retries: int,
    ) -> ImplementationPlan:
        captured["system"] = messages[0].content  # type: ignore[index]
        return make_plan()

    monkeypatch.setattr(nodes_module, "invoke_structured", fake_invoke_structured)

    state: WorkflowState = {
        "brief": "Do the work",
        "plan": None,
        "critique": None,
        "language": "en",
    }

    planner_node(state, model=object(), provider="openai", max_retries=1)  # type: ignore[arg-type]

    assert "Write the entire response in English (en)" in captured["system"]


def test_run_agent_records_and_inherits_the_output_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeGraph:
        def invoke(self, state: WorkflowState) -> WorkflowState:
            captured.update(state)
            return state

    monkeypatch.setattr(
        "work_planner.graph.build_graph", lambda **kwargs: FakeGraph()
    )

    fresh = run_agent("Do the work", model=object(), language="English")  # type: ignore[arg-type]
    assert fresh["language"] == "en"

    inherited = run_agent(  # type: ignore[arg-type]
        "Do the work",
        model=object(),
        initial_state={"language": "pl"},
    )
    assert inherited["language"] == "pl"

    overridden = run_agent(  # type: ignore[arg-type]
        "Do the work",
        model=object(),
        language="en",
        initial_state={"language": "pl"},
    )
    assert overridden["language"] == "en"
    assert captured["language"] == "en"


def test_output_records_the_selected_domain() -> None:
    state: WorkflowState = {
        "brief": "Rebalance a portfolio",
        "domain": "finance",
        "research": None,
        "sources": [],
        "research_error": None,
        "plan": make_plan(),
        "critique": None,
        "evaluations": 0,
        "approved": False,
    }

    document = build_document(
        state, provider="openai", model_name="gpt-5-mini", max_iterations=2
    )

    assert document["domain"] == "finance"
    assert "**Domain:** finance" in render_markdown(document)


def test_output_defaults_to_the_software_domain_for_older_states() -> None:
    state: WorkflowState = {
        "brief": "Add caching",
        "plan": make_plan(),
        "evaluations": 0,
        "approved": False,
    }

    document = build_document(
        state, provider="openai", model_name="gpt-5-mini", max_iterations=2
    )

    assert document["domain"] == "software"


def test_cli_exposes_the_domain_choice() -> None:
    args = build_parser().parse_args(["Do something", "--domain", "ai"])

    assert args.domain == "ai"
