"""Common parts of the LLM attacks (T2.2, T2.3): locked prompts, placeholders, extraction.

The texts are in ``configs/prompt/attacks/``. Each cell carries among its parameters the
expected SHA-256 of each file it uses (``configs/attack/t2_*.yaml``): the file is compared with
that value when loaded (``ConfigError`` if different) and, being in the parameters, the hash
enters ``attack_params_hash``. Changing a prompt therefore requires updating the value and
produces new cells, without mixing results of different texts (like ``system_prompt_sha256`` of
the generation).

Attributes:
    LANGUAGE_NAMES: Display name of each language, for the prompts.
    LLM_PARAMS: Parameters required by every LLM cell.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from functools import cache
from typing import Any

from bench.attacks.base import AttackContext, AttackOutcome, outcome, tool_error
from bench.attacks.llm import Completion
from bench.config.builder import config_dir
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import FencedCodeExtractor

LANGUAGE_NAMES: dict[Language, str] = {
    Language.PYTHON: "Python",
    Language.JAVA: "Java",
    Language.CPP: "C++",
    Language.JAVASCRIPT: "JavaScript",
}
LLM_PARAMS = ("attacker", "max_new_tokens", "batch_size")


def prompt_path_sha256(name: str) -> str:
    """Returns the SHA-256 of ``configs/prompt/attacks/<name>.txt``.

    Args:
        name: Prompt name.

    Returns:
        The hex digest.
    """
    path = config_dir() / "prompt" / "attacks" / f"{name}.txt"
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def load_prompt(name: str, expected_sha256: str) -> str:
    """Returns the text of ``configs/prompt/attacks/<name>.txt`` if its SHA-256 is the approved one.

    Args:
        name: Prompt name.
        expected_sha256: Approved SHA-256.

    Returns:
        The text.

    Raises:
        ConfigError: If the file is missing or its SHA-256 differs.
    """
    path = config_dir() / "prompt" / "attacks" / f"{name}.txt"
    if not path.is_file():
        raise ConfigError(f"missing attack prompt {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ConfigError(
            f"{path}: sha256 {actual} != {expected_sha256} in configs/attack (approved text)"
        )
    return path.read_text(encoding="utf-8")


def render(template: str, language: Language, code: str, target: Language | None = None) -> str:
    """Fills the placeholders of a template.

    The placeholders are ``{{ language }}``, ``{{ tag }}``, ``{{ code }}`` and
    ``{{ target_language }}``.

    Args:
        template: Template.
        language: Language of the code.
        code: Code, without final newlines.
        target: Target language, if any.

    Returns:
        The prompt.
    """
    text = template.replace("{{ language }}", LANGUAGE_NAMES[language])
    if target is not None:
        text = text.replace("{{ target_language }}", LANGUAGE_NAMES[target])
    return text.replace("{{ tag }}", str(language)).replace("{{ code }}", code.rstrip("\n"))


def messages(system: str, user: str) -> list[dict[str, str]]:
    """Returns the chat conversation with the system and the user message."""
    return [{"role": "system", "content": system.strip()}, {"role": "user", "content": user}]


def require_llm_params(attack_id: str, params: Mapping[str, Any], extra: tuple[str, ...]) -> None:
    """Checks the required parameters of the cell (decoding and SHA-256 of the prompts).

    Args:
        attack_id: Attack id, for the message.
        params: Parameters of the cell.
        extra: Required parameters besides ``LLM_PARAMS``.

    Raises:
        ConfigError: If a parameter is missing.
    """
    missing = [k for k in (*LLM_PARAMS, *extra) if k not in params]
    if missing:
        raise ConfigError(f"{attack_id}: missing parameters {missing} in configs/attack")


def completion_detail(prefix: str, completion: Completion) -> dict[str, Any]:
    """Returns the new tokens and the truncation flag of a completion, with ``prefix``."""
    return {
        f"{prefix}new_tokens": completion.new_tokens,
        f"{prefix}truncated": completion.truncated,
    }


def final_outcome(
    original: str,
    completion: Completion,
    ctx: AttackContext,
    language: Language,
    extractor: FencedCodeExtractor,
    detail: dict[str, Any],
) -> AttackOutcome:
    """Builds the outcome from the code extracted with rule D4 from the final answer.

    Failed extraction: ``TOOL_ERROR`` with the original code (the sample stays in the metrics,
    I1 and I5). Code equal to the original except for final newlines: ``UNCHANGED``.

    Args:
        original: Original code.
        completion: Final answer of the LLM.
        ctx: Context of the attack (the problem, if any).
        language: Language.
        extractor: Code extractor.
        detail: Detail of the attack.

    Returns:
        The outcome.
    """
    if ctx.problem is not None:
        code, ok = extractor.extract(completion.text, ctx.problem)
    else:
        selected = extractor.select(completion.text, language)
        code, ok = (selected or "", selected is not None)
    detail = {**detail, **completion_detail("", completion), "extraction_ok": ok}
    if not ok:
        return tool_error(original, "extraction failed", detail)
    if code.rstrip("\n") == original.rstrip("\n"):
        return outcome(original, original, detail)
    return outcome(original, code, detail)
