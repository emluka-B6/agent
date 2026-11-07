"""Tests for translating an existing plan artifact."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from work_planner import translate as translate_module
from work_planner.translate import (
    TranslationBatch,
    TranslationItem,
    translate_document,
)

TRANSLATED_AT = "2026-11-07T12:00:00+00:00"


def make_artifact() -> dict[str, Any]:
    return {
        "brief": "Zorganizuj dokumenty B2B",
        "domain": "software",
        "generated_at": "2026-10-20T14:27:28+00:00",
        "status": "approved",
        "approved": True,
        "summary": "Zbudować rejestr dokumentów.",
        "subtasks": [
            {
                "id": "T1",
                "title": "Szkielet aplikacji",
                "description": "Utwórz szkielet.",
                "implementation_prompt": "Utwórz szkielet z testami.",
                "depends_on": [],
                "files": ["src/app.py"],
                "acceptance_criteria": ["Testy przechodzą"],
                "verification": "pytest",
                "complexity": "small",
                "risks": ["Brak"],
            }
        ],
        "assumptions": ["Python 3.12"],
        "open_questions": [
            {
                "question": "Która baza?",
                "options": ["SQLite", "PostgreSQL"],
                "recommended": "SQLite",
                "answer": "PostgreSQL",
                "answered_at": "2026-10-31T10:00:00+00:00",
            }
        ],
        "definition_of_done": ["Rejestr działa"],
        "review": {
            "approved": True,
            "summary": "Gotowe",
            "blocking_issues": [],
            "suggestions": ["Dodaj dokumentację"],
        },
        "research": {
            "summary": {
                "key_facts": ["Fakt"],
                "constraints": ["Ograniczenie"],
                "recommended_approach": "Podejście",
                "assumptions": ["Założenie"],
            },
            "sources": [
                {
                    "title": "Źródło",
                    "url": "https://example.com",
                    "snippet": "Snippet",
                }
            ],
            "error": None,
        },
        "metadata": {
            "provider": "openai",
            "model": "gpt-5-mini",
            "language": "pl",
        },
    }


def translation_payload(messages: Any) -> list[dict[str, str]]:
    """Read the JSON payload that the translator sends to the model."""
    content = messages[1].content
    marker = "Values to translate (JSON array of objects with key and text):\n"
    return json.loads(content.split(marker, 1)[1])


def install_fake_translator(
    monkeypatch: pytest.MonkeyPatch,
    *,
    only_keys: set[str] | None = None,
    mismatch_choices: bool = False,
) -> list[list[dict[str, str]]]:
    """Replace the LLM call and return the payloads it received."""
    calls: list[list[dict[str, str]]] = []

    def fake_invoke_structured(
        model: object,
        schema: type[TranslationBatch],
        provider: str,
        messages: Any,
        label: str,
        max_retries: int,
    ) -> TranslationBatch:
        payload = translation_payload(messages)
        calls.append(payload)
        items: list[TranslationItem] = []
        for entry in payload:
            key = entry["key"]
            if only_keys is not None and key not in only_keys:
                continue
            if mismatch_choices and (
                key.endswith(".recommended") or key.endswith(".answer")
            ):
                text = f"EN:{key}"
            else:
                text = f"EN:{entry['text']}"
            items.append(TranslationItem(key=key, text=text))
        return TranslationBatch(items=items)

    monkeypatch.setattr(
        translate_module, "invoke_structured", fake_invoke_structured
    )
    return calls


def test_translate_document_translates_human_readable_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_translator(monkeypatch)
    document = make_artifact()

    translated = translate_document(
        document,
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
        source_name="output-pl.json",
        model_name="gpt-5-mini",
        translated_at=TRANSLATED_AT,
    )

    assert translated["summary"] == "EN:Zbudować rejestr dokumentów."
    task = translated["subtasks"][0]
    assert task["title"] == "EN:Szkielet aplikacji"
    assert task["description"] == "EN:Utwórz szkielet."
    assert task["implementation_prompt"] == "EN:Utwórz szkielet z testami."
    assert task["acceptance_criteria"] == ["EN:Testy przechodzą"]
    assert task["verification"] == "EN:pytest"
    assert task["risks"] == ["EN:Brak"]
    assert translated["assumptions"] == ["EN:Python 3.12"]
    assert translated["definition_of_done"] == ["EN:Rejestr działa"]
    assert translated["review"]["summary"] == "EN:Gotowe"
    assert translated["review"]["suggestions"] == ["EN:Dodaj dokumentację"]
    assert translated["research"]["summary"]["key_facts"] == ["EN:Fakt"]
    assert translated["research"]["summary"]["constraints"] == ["EN:Ograniczenie"]
    assert (
        translated["research"]["summary"]["recommended_approach"]
        == "EN:Podejście"
    )

    # Structural fields must never be translated.
    assert task["id"] == "T1"
    assert task["depends_on"] == []
    assert task["files"] == ["src/app.py"]
    assert task["complexity"] == "small"
    assert translated["brief"] == "Zorganizuj dokumenty B2B"
    assert translated["research"]["sources"][0]["url"] == "https://example.com"
    assert translated["metadata"]["provider"] == "openai"
    assert translated["metadata"]["model"] == "gpt-5-mini"

    # The input document is unchanged.
    assert document["summary"] == "Zbudować rejestr dokumentów."

    metadata = translated["metadata"]
    assert metadata["language"] == "en"
    assert metadata["translated_from"] == "output-pl.json"
    assert metadata["translated_at"] == TRANSLATED_AT
    assert metadata["translation_provider"] == "openai"
    assert metadata["translation_model"] == "gpt-5-mini"


def test_translate_document_realigns_choice_fields_to_translated_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_translator(monkeypatch, mismatch_choices=True)

    translated = translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
    )

    question = translated["open_questions"][0]
    assert question["question"] == "EN:Która baza?"
    assert question["options"] == ["EN:SQLite", "EN:PostgreSQL"]
    # The model's separate rendering of the choices is discarded in favour of
    # the translated options, so the viewer can still highlight an answer.
    assert question["recommended"] == "EN:SQLite"
    assert question["answer"] == "EN:PostgreSQL"


def test_translate_document_keeps_original_text_for_missing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_translator(monkeypatch, only_keys={"summary"})

    translated = translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
    )

    assert translated["summary"] == "EN:Zbudować rejestr dokumentów."
    assert translated["subtasks"][0]["title"] == "Szkielet aplikacji"
    assert translated["metadata"]["language"] == "en"


def test_translate_document_rejects_auto_language() -> None:
    with pytest.raises(ValueError, match="concrete target language"):
        translate_document(
            make_artifact(),
            model=object(),  # type: ignore[arg-type]
            provider="openai",
            language="auto",
        )


def test_translate_document_reports_an_empty_model_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        translate_module,
        "invoke_structured",
        lambda *args, **kwargs: TranslationBatch(items=[]),
    )

    with pytest.raises(RuntimeError, match="no translated values"):
        translate_document(
            make_artifact(),
            model=object(),  # type: ignore[arg-type]
            provider="openai",
            language="en",
        )


def test_translate_document_splits_long_artifacts_into_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(translate_module, "TRANSLATION_BATCH_CHARS", 40)
    calls = install_fake_translator(monkeypatch)

    translated = translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
    )

    assert len(calls) > 1
    assert translated["summary"] == "EN:Zbudować rejestr dokumentów."
    assert translated["subtasks"][0]["title"] == "EN:Szkielet aplikacji"


def test_translate_document_handles_legacy_string_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_translator(monkeypatch)
    document = make_artifact()
    document["open_questions"] = ["Która baza?"]

    translated = translate_document(
        document,
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
    )

    assert translated["open_questions"] == ["EN:Która baza?"]


def test_translate_document_reports_batch_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(translate_module, "TRANSLATION_BATCH_CHARS", 40)
    install_fake_translator(monkeypatch)
    stream = io.StringIO()

    translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
        model_name="gpt-5-mini",
        stream=stream,
    )

    progress = stream.getvalue()
    assert "[translation] translating" in progress
    assert "into English (en)" in progress
    assert "(provider=openai, model=gpt-5-mini)" in progress
    assert "batch 1/" in progress
    assert "keys: summary" in progress
    assert " done in " in progress
    assert "[translation] finished:" in progress
    assert "kept in source language" not in progress


def test_translate_document_reports_fields_kept_in_source_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_translator(monkeypatch, only_keys={"summary"})
    stream = io.StringIO()

    translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
        stream=stream,
    )

    progress = stream.getvalue()
    assert "kept in source language" in progress
    assert "kept original text for: assumptions.0" in progress


def test_translate_document_reports_a_failed_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_invoke_structured(*args: object, **kwargs: object) -> object:
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(
        translate_module, "invoke_structured", fake_invoke_structured
    )
    stream = io.StringIO()

    with pytest.raises(RuntimeError, match="provider exploded"):
        translate_document(
            make_artifact(),
            model=object(),  # type: ignore[arg-type]
            provider="openai",
            language="en",
            stream=stream,
        )

    progress = stream.getvalue()
    assert "batch 1/1: failed after" in progress
    assert "[translation] finished:" not in progress


def test_translate_document_reports_when_nothing_is_translatable() -> None:
    stream = io.StringIO()

    translated = translate_document(
        {"brief": "Zrób to", "subtasks": []},
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="en",
        stream=stream,
    )

    assert "no translatable fields found" in stream.getvalue()
    assert translated["metadata"]["language"] == "en"


def test_translation_prompt_names_the_target_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake_invoke_structured(
        model: object,
        schema: type[TranslationBatch],
        provider: str,
        messages: Any,
        label: str,
        max_retries: int,
    ) -> TranslationBatch:
        seen.append(messages[0].content)
        payload = translation_payload(messages)
        return TranslationBatch(
            items=[
                TranslationItem(
                    key=payload[0]["key"],
                    text="translated",
                )
            ]
        )

    monkeypatch.setattr(
        translate_module, "invoke_structured", fake_invoke_structured
    )

    translate_document(
        make_artifact(),
        model=object(),  # type: ignore[arg-type]
        provider="openai",
        language="Polish",
    )

    assert "Translate every supplied value into Polish (pl)" in seen[0]


def write_source(tmp_path: Path) -> Path:
    path = tmp_path / "output-pl.json"
    path.write_text(
        json.dumps(make_artifact(), ensure_ascii=False), encoding="utf-8"
    )
    return path


def test_cli_writes_a_translated_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from translate import main

    source = write_source(tmp_path)
    install_fake_translator(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr(
        "translate.build_model", lambda provider, model: object()
    )

    exit_code = main(
        [str(source), "--lang", "en", "--output-dir", str(tmp_path)]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "[translation] batch 1/" in captured.err
    assert "[translation] finished:" in captured.err
    output_path = Path(captured.out.strip())
    assert output_path.exists()
    translated = json.loads(output_path.read_text(encoding="utf-8"))
    assert translated["metadata"]["language"] == "en"
    assert translated["metadata"]["translated_from"] == source.name
    assert translated["subtasks"][0]["id"] == "T1"
    assert translated["summary"].startswith("EN:")
    # The source artifact is never overwritten.
    assert json.loads(source.read_text(encoding="utf-8"))["summary"].startswith(
        "Zbudować"
    )


def test_cli_can_write_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from translate import main

    source = write_source(tmp_path)
    install_fake_translator(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr(
        "translate.build_model", lambda provider, model: object()
    )

    exit_code = main(
        [
            str(source),
            "--lang",
            "en",
            "--format",
            "markdown",
            "--output-dir",
            str(tmp_path),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    output_path = Path(captured.out.strip())
    assert output_path.suffix == ".md"
    rendered = output_path.read_text(encoding="utf-8")
    assert "**Language:** en" in rendered
    assert "EN:" in rendered


def test_cli_rejects_auto_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from translate import main

    exit_code = main([str(write_source(tmp_path)), "--lang", "auto"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "concrete language" in captured.err


def test_cli_reports_a_missing_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from translate import main

    exit_code = main([str(tmp_path / "missing.json"), "--lang", "en"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "artifact not found" in captured.err


def test_cli_rejects_a_markdown_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from translate import main

    path = tmp_path / "output-report.md"
    path.write_text("# Implementation plan\n", encoding="utf-8")

    exit_code = main([str(path), "--lang", "en"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "only JSON artifacts can be translated" in captured.err


def test_cli_exposes_the_language_and_format_options() -> None:
    from translate import build_parser

    args = build_parser().parse_args(["plan.json", "--lang", "pl"])

    assert args.lang == "pl"
    assert args.format == "json"

