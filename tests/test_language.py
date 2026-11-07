"""Tests for output-language selection and prompt instructions."""

from __future__ import annotations

from work_planner.language import (
    AUTO_LANGUAGE,
    language_label,
    language_name,
    language_rule,
    normalize_language,
)


def test_auto_is_the_default_language() -> None:
    assert AUTO_LANGUAGE == "auto"
    assert normalize_language(None) == AUTO_LANGUAGE
    assert normalize_language("") == AUTO_LANGUAGE
    assert normalize_language("  AUTO ") == AUTO_LANGUAGE


def test_language_codes_and_names_normalize_to_the_same_key() -> None:
    assert normalize_language("en") == "en"
    assert normalize_language("EN") == "en"
    assert normalize_language("English") == "en"
    assert normalize_language("polish") == "pl"
    assert language_name("pl") == "Polish"
    assert language_name("Polish") == "Polish"


def test_unknown_language_is_kept_as_written() -> None:
    assert normalize_language("Klingon") == "Klingon"
    assert language_name("Klingon") == "Klingon"


def test_language_label_includes_the_code_when_it_is_known() -> None:
    assert language_label("en") == "English (en)"
    assert language_label("Polish") == "Polish (pl)"
    assert language_label("Klingon") == "Klingon"
    assert language_label(AUTO_LANGUAGE) == AUTO_LANGUAGE


def test_auto_rule_follows_the_brief() -> None:
    rule = language_rule(None)

    assert "Write in the same language as the brief" in rule
    assert "English" not in rule
    assert "Polish" not in rule


def test_explicit_rule_names_the_target_language() -> None:
    rule = language_rule("en")

    assert "Write the entire response in English (en)" in rule
    assert "even when the brief or the research is written in another language" in rule
    assert "Do not switch languages" in rule
    assert "same language as the brief" not in rule


def test_explicit_rule_accepts_a_language_name() -> None:
    rule = language_rule("Polish")

    assert "Write the entire response in Polish (pl)" in rule
