import pytest


@pytest.fixture
def clean_planner_cli_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use CLI defaults rather than settings inherited from the shell or .env."""
    for name in (
        "LLM_PROVIDER",
        "OPENAI_MODEL",
        "DEEPSEEK_MODEL",
        "PLAN_DOMAIN",
        "ISSUE_DOMAIN",
        "PLAN_LANGUAGE",
    ):
        monkeypatch.delenv(name, raising=False)