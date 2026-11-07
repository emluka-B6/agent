"""Translate an existing planning artifact into another language.

``agent.py --lang`` controls the language of a new plan. This module handles
the other case: an artifact that was generated before the language was chosen,
or one whose language should change after review. It rewrites only the
human-readable fields, leaving ids, dependencies, file paths, URLs, source
snippets, and the original brief intact.

Translation is a separate pass on purpose. A resumed run applies a revision
patch, so it would translate only the subtasks the planner touches and leave
the rest in the old language. Rewriting the whole artifact keeps every field
consistent.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TextIO

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from work_planner.config import DEFAULT_MAX_RETRIES
from work_planner.language import AUTO_LANGUAGE, language_label, normalize_language
from work_planner.llm import invoke_structured

#: Maximum number of characters sent in one translation request. A detailed
#: plan can be larger than the provider's output budget, so long artifacts are
#: translated in several batches and the responses are merged.
TRANSLATION_BATCH_CHARS = 12_000

#: Path inside the artifact. String parts address mappings, integer parts
#: address lists.
PathPart = str | int

TRANSLATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a professional translator working on a planning "
            "artifact. Translate every supplied value into {language}. Preserve "
            "the meaning, tone, formatting, Markdown, and line breaks. Keep "
            "code identifiers, commands, file paths, URLs, product names, "
            "abbreviations, and proper nouns unchanged. Return exactly one item "
            "for every input key: copy each key exactly and do not add, remove, "
            "merge, reorder, or split items.",
        ),
        (
            "user",
            "Values to translate (JSON array of objects with key and text):\n"
            "{payload}",
        ),
    ]
)


class TranslationItem(BaseModel):
    """One translated value, identified by its opaque key."""

    key: str = Field(description="Opaque key copied exactly from the input.")
    text: str = Field(description="The translated text.")


class TranslationBatch(BaseModel):
    """All translated values returned for one request."""

    items: list[TranslationItem] = Field(
        default_factory=list,
        description="One item per input key, in the same order.",
    )


def _duration(seconds: float) -> str:
    """Render a short elapsed time such as ``1m 4s`` or ``12.3s``."""
    if seconds >= 60:
        minutes, remainder = divmod(seconds, 60)
        return f"{int(minutes)}m {remainder:.0f}s"
    return f"{seconds:.1f}s"


def _key_preview(keys: Iterable[str], limit: int = 5) -> str:
    """Return a short comma-separated preview of ``keys``."""
    listed = list(keys)
    preview = ", ".join(listed[:limit])
    hidden = len(listed) - limit
    if hidden > 0:
        preview += f", ... (+{hidden} more)"
    return preview


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """Return ``count`` followed by the matching singular or plural noun."""
    noun = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {noun}"


@dataclass
class TranslationReporter:
    """Print translation progress to a console stream.

    Translation runs one LLM call per batch, so a correct run can stay silent
    for a minute or two. The reporter announces every batch before the call and
    its duration afterwards, which distinguishes "still translating" from a
    hung process.

    All output goes to stderr by default so stdout stays reserved for the
    output path printed by ``translate.py``. ``stream`` is optional and is
    resolved at call time, which keeps test capture working as expected.
    """

    stream: TextIO | None = None

    def _emit(self, message: str) -> None:
        print(message, file=self.stream or sys.stderr, flush=True)

    def started(
        self,
        *,
        values: int,
        batches: int,
        language: str,
        provider: str,
        model_name: str | None,
    ) -> None:
        model = f", model={model_name}" if model_name else ""
        self._emit(
            f"[translation] translating {_plural(values, 'value')} into "
            f"{language_label(language)} in "
            f"{_plural(batches, 'batch', 'batches')} "
            f"(provider={provider}{model})..."
        )

    def nothing_to_translate(self) -> None:
        self._emit(
            "[translation] no translatable fields found; copying the "
            "artifact as-is."
        )

    def batch_started(
        self,
        index: int,
        total: int,
        values: int,
        chars: int,
        keys: list[str],
    ) -> None:
        self._emit(
            f"[translation] batch {index}/{total}: translating "
            f"{_plural(values, 'value')}, {chars:,} chars | "
            f"keys: {_key_preview(keys)}"
        )

    def batch_finished(
        self,
        index: int,
        total: int,
        translated: int,
        expected: int,
        elapsed: float,
    ) -> None:
        detail = f"{translated}/{expected} values"
        missing = expected - translated
        if missing > 0:
            detail += (
                f", {_plural(missing, 'value')} kept in source language"
            )
        self._emit(
            f"[translation] batch {index}/{total}: done in "
            f"{_duration(elapsed)} | {detail}"
        )

    def batch_failed(self, index: int, total: int, elapsed: float) -> None:
        self._emit(
            f"[translation] batch {index}/{total}: failed after "
            f"{_duration(elapsed)}"
        )

    def finished(
        self,
        *,
        translated: int,
        total: int,
        missing_keys: list[str],
        elapsed: float,
    ) -> None:
        detail = (
            f"translated {translated}/{total} values in {_duration(elapsed)}"
        )
        if missing_keys:
            detail += (
                f" | {_plural(len(missing_keys), 'value')} kept in source "
                "language"
            )
        self._emit(f"[translation] finished: {detail}")
        if missing_keys:
            self._emit(
                "[translation] kept original text for: "
                f"{_key_preview(missing_keys, limit=10)}"
            )


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _path_key(path: tuple[PathPart, ...]) -> str:
    """Return a stable key such as ``subtasks.0.title``."""
    return ".".join(str(part) for part in path)


def _translatable_fields(
    document: dict[str, Any],
) -> list[tuple[tuple[PathPart, ...], str]]:
    """Return ``(path, text)`` pairs for every human-readable field.

    The list is a whitelist rather than a recursive walk: ids, dependencies,
    file paths, URLs, dates, and metadata must never be sent to the translator.
    """
    fields: list[tuple[tuple[PathPart, ...], str]] = []

    def add(path: tuple[PathPart, ...], value: Any) -> None:
        if isinstance(value, str) and value.strip():
            fields.append((path, value))

    add(("summary",), document.get("summary"))
    for index, item in enumerate(_as_list(document.get("assumptions"))):
        add(("assumptions", index), item)
    for index, item in enumerate(_as_list(document.get("definition_of_done"))):
        add(("definition_of_done", index), item)

    for index, question in enumerate(_as_list(document.get("open_questions"))):
        if isinstance(question, str):
            add(("open_questions", index), question)
        elif isinstance(question, dict):
            add(("open_questions", index, "question"), question.get("question"))
            for option_index, option in enumerate(
                _as_list(question.get("options"))
            ):
                add(("open_questions", index, "options", option_index), option)
            add(
                ("open_questions", index, "recommended"),
                question.get("recommended"),
            )
            add(("open_questions", index, "answer"), question.get("answer"))

    for index, task in enumerate(_as_list(document.get("subtasks"))):
        if not isinstance(task, dict):
            continue
        for field in (
            "title",
            "description",
            "implementation_prompt",
            "verification",
        ):
            add(("subtasks", index, field), task.get(field))
        for field in ("acceptance_criteria", "risks"):
            for item_index, item in enumerate(_as_list(task.get(field))):
                add(("subtasks", index, field, item_index), item)

    review = document.get("review")
    if isinstance(review, dict):
        add(("review", "summary"), review.get("summary"))
        for field in ("blocking_issues", "suggestions"):
            for index, item in enumerate(_as_list(review.get(field))):
                add(("review", field, index), item)

    research = document.get("research")
    if isinstance(research, dict):
        summary = research.get("summary")
        if isinstance(summary, dict):
            add(
                ("research", "summary", "recommended_approach"),
                summary.get("recommended_approach"),
            )
            for field in ("key_facts", "constraints", "assumptions"):
                for index, item in enumerate(_as_list(summary.get(field))):
                    add(("research", "summary", field, index), item)

    return fields


def _set_path(
    document: dict[str, Any], path: tuple[PathPart, ...], value: str
) -> None:
    """Assign ``value`` at ``path`` inside a deep-copied artifact."""
    target: Any = document
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value


def _batches(
    fields: list[tuple[tuple[PathPart, ...], str]],
) -> Iterable[list[tuple[tuple[PathPart, ...], str]]]:
    """Split the fields so one request stays below the output budget."""
    batch: list[tuple[tuple[PathPart, ...], str]] = []
    size = 0
    for path, text in fields:
        if batch and size + len(text) > TRANSLATION_BATCH_CHARS:
            yield batch
            batch = []
            size = 0
        batch.append((path, text))
        size += len(text)
    if batch:
        yield batch


def _translate_batch(
    model: BaseChatModel,
    provider: str,
    language: str,
    fields: list[tuple[tuple[PathPart, ...], str]],
    max_retries: int,
) -> dict[str, str]:
    """Translate one batch and return a key-to-text mapping."""
    payload = [{"key": _path_key(path), "text": text} for path, text in fields]
    messages = TRANSLATION_PROMPT.format_messages(
        language=language_label(language),
        payload=json.dumps(payload, ensure_ascii=False, indent=2),
    )
    raw_batch = invoke_structured(
        model,
        TranslationBatch,
        provider,
        messages,
        "translation",
        max_retries,
    )
    batch = TranslationBatch.model_validate(raw_batch)
    return {
        item.key.strip(): item.text
        for item in batch.items
        if item.key.strip() and item.text.strip()
    }


def _realign_choice(
    translated: dict[str, Any], original: dict[str, Any]
) -> None:
    """Keep ``recommended`` and ``answer`` equal to a translated option.

    The options are translated individually, so the model may translate the
    choice fields to slightly different wording. When the original value matched
    an option exactly, reuse the translated option instead of the model's
    separate rendering of the same choice.
    """
    original_options = _as_list(original.get("options"))
    translated_options = _as_list(translated.get("options"))
    for field in ("recommended", "answer"):
        value = original.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        for index, option in enumerate(original_options):
            if (
                isinstance(option, str)
                and option == value
                and index < len(translated_options)
            ):
                translated[field] = translated_options[index]
                break


def translate_document(
    document: dict[str, Any],
    *,
    model: BaseChatModel,
    provider: str,
    language: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    source_name: str | None = None,
    model_name: str | None = None,
    translated_at: str | None = None,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    """Return a translated copy of a planning artifact.

    Only human-readable fields are rewritten. ``id``, ``depends_on``, ``files``,
    ``complexity``, URLs, research snippets, the original brief, and the
    accounting metadata stay unchanged. A key that is missing from the model
    response keeps its original text, so a partial response never deletes
    content.

    ``language`` must be a concrete language; ``auto`` is rejected because
    there is no brief to detect a language from.

    Progress is printed to ``stream`` (stderr by default): the planned field and
    batch counts, the keys of every batch, each batch's duration, and any field
    that kept its source text.
    """
    if not isinstance(document, dict):
        raise ValueError("the artifact must be a JSON object.")

    target_language = normalize_language(language)
    if target_language == AUTO_LANGUAGE:
        raise ValueError(
            "choose a concrete target language; 'auto' means the language of "
            "the brief and only applies to a new plan."
        )

    translated_document = copy.deepcopy(document)
    fields = _translatable_fields(document)
    batches = list(_batches(fields))
    reporter = TranslationReporter(stream=stream)

    if batches:
        reporter.started(
            values=len(fields),
            batches=len(batches),
            language=target_language,
            provider=provider,
            model_name=model_name,
        )
    else:
        reporter.nothing_to_translate()

    translations: dict[str, str] = {}
    translation_started_at = time.monotonic()
    for index, batch_fields in enumerate(batches, start=1):
        keys = [_path_key(path) for path, _text in batch_fields]
        reporter.batch_started(
            index,
            len(batches),
            len(batch_fields),
            sum(len(text) for _path, text in batch_fields),
            keys,
        )
        batch_started_at = time.monotonic()
        try:
            batch_translations = _translate_batch(
                model,
                provider,
                target_language,
                batch_fields,
                max_retries,
            )
        except Exception:
            reporter.batch_failed(
                index, len(batches), time.monotonic() - batch_started_at
            )
            raise
        translations.update(batch_translations)
        reporter.batch_finished(
            index,
            len(batches),
            sum(1 for key in keys if key in batch_translations),
            len(batch_fields),
            time.monotonic() - batch_started_at,
        )

    if fields:
        missing_keys = [
            _path_key(path)
            for path, _original_text in fields
            if not translations.get(_path_key(path), "").strip()
        ]
        reporter.finished(
            translated=len(fields) - len(missing_keys),
            total=len(fields),
            missing_keys=missing_keys,
            elapsed=time.monotonic() - translation_started_at,
        )

    if fields and not translations:
        raise RuntimeError("the translation model returned no translated values.")

    for path, _original_text in fields:
        translated_text = translations.get(_path_key(path), "").strip()
        if translated_text:
            _set_path(translated_document, path, translated_text)

    original_questions = _as_list(document.get("open_questions"))
    translated_questions = _as_list(
        translated_document.get("open_questions")
    )
    for index, original_question in enumerate(original_questions):
        if not isinstance(original_question, dict):
            continue
        if index >= len(translated_questions):
            continue
        translated_question = translated_questions[index]
        if isinstance(translated_question, dict):
            _realign_choice(translated_question, original_question)

    metadata = translated_document.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        translated_document["metadata"] = metadata
    metadata["language"] = target_language
    if source_name:
        metadata["translated_from"] = source_name
    metadata["translated_at"] = (
        translated_at or datetime.now(timezone.utc).isoformat()
    )
    metadata["translation_provider"] = provider
    if model_name:
        metadata["translation_model"] = model_name

    return translated_document

