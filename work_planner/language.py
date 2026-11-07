"""Output-language selection and the instruction injected into every prompt.

The planner, research, and critic prompts all end with the same language rule.
``auto`` keeps the historical behaviour (the model follows the language of the
brief). An explicit language is stronger: it tells the model which language to
use even when the brief, the domain vocabulary, or the web snippets are written
in another language. That matters for briefs that are written in English but
talk about a country-specific process, because the surrounding terms otherwise
pull the generated plan into that country's language.
"""

from __future__ import annotations

#: Value that keeps the output in the language of the brief.
AUTO_LANGUAGE = "auto"

#: Human-readable names for the ISO 639-1 codes accepted by ``--lang``.
#: A caller may pass either the code (``en``) or the name (``English``).
LANGUAGE_NAMES: dict[str, str] = {
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "hu": "Hungarian",
    "it": "Italian",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "sk": "Slovak",
    "sv": "Swedish",
    "tr": "Turkish",
    "uk": "Ukrainian",
}


def normalize_language(value: str | None) -> str:
    """Return a canonical language key.

    ``None``, an empty string, and ``auto`` all mean "same as the brief".
    A known ISO 639-1 code or language name is mapped to its code. Any other
    non-empty value is kept as written so a caller can request a language that
    is not in :data:`LANGUAGE_NAMES` without changing the code.
    """
    text = (value or "").strip()
    if not text or text.casefold() == AUTO_LANGUAGE:
        return AUTO_LANGUAGE

    lowered = text.casefold()
    if lowered in LANGUAGE_NAMES:
        return lowered
    for code, name in LANGUAGE_NAMES.items():
        if lowered == name.casefold():
            return code
    return text


def language_name(value: str | None) -> str:
    """Return the human-readable name of a language key."""
    key = normalize_language(value)
    if key == AUTO_LANGUAGE:
        return AUTO_LANGUAGE
    return LANGUAGE_NAMES.get(key, key)


def language_label(value: str | None) -> str:
    """Return ``English (en)`` for a code, or the name alone when it has none."""
    key = normalize_language(value)
    if key == AUTO_LANGUAGE:
        return AUTO_LANGUAGE
    name = language_name(key)
    return name if key == name else f"{name} ({key})"


def language_rule(value: str | None) -> str:
    """Return the system-prompt instruction for the requested language.

    The rule is deliberately explicit. "Write in the same language as the
    brief" is a useful default, but models sometimes follow the language of the
    surrounding domain vocabulary instead (for example a Polish B2B brief
    written in English). Naming the target language removes that ambiguity.
    """
    key = normalize_language(value)
    if key == AUTO_LANGUAGE:
        return (
            "Write in the same language as the brief. Keep code identifiers, "
            "file paths, product names, and proper nouns unchanged."
        )

    label = language_label(key)
    return (
        f"Write the entire response in {label}, even when the brief or the "
        "research is written in another language. Do not switch languages; keep "
        "code identifiers, file paths, product names, and proper nouns unchanged."
    )
