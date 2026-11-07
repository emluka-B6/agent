#!/usr/bin/env python3
"""Translate an existing plan JSON artifact into another language.

This is a separate entry point from ``agent.py`` because translation is not a
new planning run: it rewrites the human-readable fields of an artifact while
keeping its ids, dependencies, files, sources, and metadata structure. It is
useful for plans generated before ``--lang`` existed, or when the target
language is chosen after the plan has been reviewed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from work_planner.config import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_OUTPUT_DIR,
    SUPPORTED_PROVIDERS,
)
from work_planner.language import AUTO_LANGUAGE, normalize_language
from work_planner.llm import (
    build_model,
    normalize_provider,
    resolve_model_name,
)
from work_planner.output import unique_output_path, write_output
from work_planner.translate import translate_document

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="translate.py",
        description=(
            "Translate the human-readable fields of an existing plan JSON "
            "artifact while preserving ids, dependencies, files, sources, and "
            "metadata."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python translate.py outputs/output-abc123.json --lang en\n"
            "  python translate.py outputs/output-abc123.json --lang pl "
            "--format markdown\n"
            "  python translate.py outputs/output-abc123.json --lang en "
            "--provider deepseek\n"
        ),
    )
    parser.add_argument(
        "artifact", help="Path to the JSON artifact to translate."
    )
    parser.add_argument(
        "--lang",
        required=True,
        metavar="LANGUAGE",
        help=(
            "Target language: an ISO 639-1 code such as en or pl, or a language "
            "name such as English or Polish."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory for the translated artifact. The file name is hashed, so "
            f"existing files are never overwritten (default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=os.getenv("LLM_PROVIDER", "openai"),
        help="LLM provider (default: LLM_PROVIDER or openai).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model ID from the provider allow-list. Defaults to OPENAI_MODEL or "
            "DEEPSEEK_MODEL, then to the provider default. Run "
            "`python agent.py --list-models` to see every supported value."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=(
            "Maximum attempts for a failing LLM call "
            f"(default: {DEFAULT_MAX_RETRIES})."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        language = normalize_language(args.lang)
        if language == AUTO_LANGUAGE:
            raise ValueError(
                "--lang must be a concrete language; 'auto' only applies to a "
                "new plan."
            )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    source = Path(args.artifact).expanduser()
    if source.suffix.lower() in {".md", ".markdown"}:
        print(
            "error: only JSON artifacts can be translated; the Markdown file "
            "is a report.",
            file=sys.stderr,
        )
        return 2
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"error: artifact not found: {source}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as exc:
        print(
            f"error: {source.name} is not a valid JSON artifact: {exc}",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"error: could not read {source}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(document, dict):
        print(
            f"error: {source.name} does not contain a planning artifact.",
            file=sys.stderr,
        )
        return 2

    try:
        provider = normalize_provider(args.provider)
        model_name = resolve_model_name(provider, args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    api_key_env = (
        "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
    )
    if not os.getenv(api_key_env):
        print(
            f"error: {api_key_env} is not set. Add it to .env or the "
            "environment.",
            file=sys.stderr,
        )
        return 2

    try:
        model = build_model(provider, model_name)
    except Exception as exc:  # noqa: BLE001 - configuration errors are user-facing
        print(f"error: could not create the chat model: {exc}", file=sys.stderr)
        return 2

    try:
        translated = translate_document(
            document,
            model=model,
            provider=provider,
            language=language,
            max_retries=args.max_retries,
            source_name=source.name,
            model_name=model_name,
        )
    except Exception as exc:  # noqa: BLE001 - report translation failures cleanly
        print(f"error: translation failed: {exc}", file=sys.stderr)
        return 1

    try:
        output_path, output_format = unique_output_path(
            translated, args.output_dir, args.format
        )
        output_path, output_format = write_output(
            translated, output_path, output_format
        )
    except Exception as exc:  # noqa: BLE001 - report output failures cleanly
        print(
            f"error: could not write the translated artifact: {exc}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Translated plan written to {output_path} "
        f"({output_format}, language={language}).",
        file=sys.stderr,
    )
    # Keep the final stdout line machine-readable: the generated file path.
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

