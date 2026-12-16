"""Translation contract: prompts, batches and repair turn (translation decision log, entry «TR»).

The contract is the option chosen in the translation decision log of wm-crosslang (entry «TR»,
2026-12-01): one translation call, ``translate(code, from, to, descriptor)``, shared by **T2.3**
(there and back) and by the **one-way translation of M6** (the experiment of wm-crosslang that
translates in one direction only). A translation call receives the code, the two languages and
the **expected descriptor** (``bench.attacks.t2.contract.Interface``):

- on the way out and in the one-way translation it is the descriptor of the source code;
- on the way back of T2.3 it is the descriptor of the **original**, so that the way back knows
  what to rebuild.

The text is the same in the three cases: the forward request JS → Python of T2.3 is identical to
the one-way request JS → Python, and M6 reuses the saved intermediate code.

**Texts** (folder ``configs/prompt/attacks/translate_b/``, locked by one SHA-256 over the files
used, ``bundle_sha256``):

- ``system.txt``: system prompt;
- ``user.txt``: request, with the placeholders ``{{ language }}``, ``{{ target_language }}``,
  ``{{ tag }}``, ``{{ target_tag }}``, ``{{ interface }}``, ``{{ notes }}`` and ``{{ code }}``;
- ``parts.txt``: sentences of the descriptor, notes per language and sentences of the repair
  turn; the notes per language describe constraints that come from the languages themselves
  (for example: Java has no free functions);
- ``oneshot.txt`` (B2 only): one synthetic example per direction, written by hand.

**Arms of the prompt pilot P1**: B1 = ``oneshot=False``; B2 = ``oneshot=True``; B3 = the better of
the two with ``repair=True`` (one repair turn per step at most, only when a static check fails).

The static checks (``bench.attacks.t2.contract.check``) look at the code only: never the tests,
the problem or the watermarking method. The module imports neither the LLM nor the extractor: it
receives them from the caller (``generate`` and ``select``), so it can be tested without a GPU.

Attributes:
    LANGUAGE_NAMES: Display name of each language, for the prompts.
    BASE_FILES: Text files used by every arm.
    ONESHOT_FILE: File of the synthetic examples (arm B2).
    EXTRACT_FAIL: Extra defect used only by the repair turn: no code block was extracted.
    NL: Newline character.
    Generate: Type of the function that sends a batch of conversations to the LLM.
    Select: Type of the function that chooses the code in an answer (step 1 of rule D4, the
        extraction of the code block; SPEC §10.6), or returns ``None``.
    FATAL: Fatal defects: the repair turn must never introduce new ones (safeguard of the
        translation decision log, entry «TR»).
    REPAIRABLE: Names of the defects that the repair turn can describe (all those of ``check``,
        plus ``EXTRACT_FAIL``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from bench.attacks.t2.contract import (
    CLASS_MISSING,
    ENTRY_MISSING,
    ENTRY_RENAMED,
    ENTRY_WRAPPED,
    EXTRA_CLASS,
    IMPORT_MISSING,
    SIGNATURE_CHANGED,
    STRAY_TOPLEVEL,
    SYNTAX_ERROR,
    TRUNCATED,
    Check,
    Interface,
    Keep,
    KeptCheck,
    check,
    check_kept,
    merge_defects,
)
from bench.domain.enums import Language
from bench.lang.parsers import ParserService, default_parsers

LANGUAGE_NAMES: dict[Language, str] = {
    Language.PYTHON: "Python",
    Language.JAVA: "Java",
    Language.CPP: "C++",
    Language.JAVASCRIPT: "JavaScript",
}
BASE_FILES = ("system.txt", "user.txt", "parts.txt")
ONESHOT_FILE = "oneshot.txt"
EXTRACT_FAIL = "extract_fail"
NL = chr(10)
_HEADER = re.compile(r"^\[([a-z_]+(?:->[a-z_]+)?(?: [a-z]+)?)\]$")


class _Completion(Protocol):
    """Answer of the LLM, as returned by ``generate``."""

    text: str
    new_tokens: int
    truncated: bool


Generate = Callable[[Sequence[list[dict[str, str]]]], Sequence[_Completion]]
Select = Callable[[str, Language], "str | None"]


def bundle_sha256(folder: Path, names: Sequence[str]) -> str:
    """Returns the SHA-256 of the files ``names`` of ``folder``.

    Args:
        folder: Folder of the texts.
        names: Names of the files.

    Returns:
        The hex digest over name and bytes of each file, in order of name.
    """
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(name.encode("utf-8") + b"\0")
        h.update((folder / name).read_bytes() + b"\0")
    return h.hexdigest()


def parse_sections(text: str) -> dict[str, str]:
    """Splits a text file into its ``[key]`` sections.

    Args:
        text: Content of the file.

    Returns:
        Key → content of the section, without leading and trailing empty lines.
    """
    out: dict[str, str] = {}
    key: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        m = _HEADER.match(line)
        if m:
            if key is not None:
                out[key] = "\n".join(lines).strip("\n")
            key, lines = m.group(1), []
        elif key is not None:
            lines.append(line)
    if key is not None:
        out[key] = "\n".join(lines).strip("\n")
    return out


@dataclass(frozen=True)
class Example:
    """Synthetic example of arm B2 for one direction.

    Attributes:
        interface: Descriptor of the example.
        source: Code to translate.
        answer: Translated code.
    """

    interface: Interface
    source: str
    answer: str


@dataclass(frozen=True)
class PromptBundle:
    """Texts of an arm (B1, or B2 with ``examples``) and their SHA-256.

    Attributes:
        system: System prompt.
        user: Template of the request.
        parts: Sections of ``parts.txt``.
        examples: Synthetic example of each direction (B2), or ``None`` (B1).
        sha256: SHA-256 of the files used.
    """

    system: str
    user: str
    parts: dict[str, str]
    examples: dict[tuple[Language, Language], Example] | None
    sha256: str


def _parse_interface(text: str) -> Interface:
    """Returns the descriptor of an example from its ``functions: a, b`` line."""
    functions: tuple[str, ...] = ()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "functions":
            functions = tuple(v.strip() for v in value.split(",") if v.strip())
    return Interface(functions=functions)


def _parse_examples(text: str) -> dict[tuple[Language, Language], Example]:
    """Returns the examples of ``oneshot.txt``, by (source, target) language."""
    sections = parse_sections(text)
    out = {}
    for key in sections:
        if not key.endswith(" interface"):
            continue
        direction = key[: -len(" interface")]
        src, tgt = (Language(x) for x in direction.split("->"))
        out[(src, tgt)] = Example(
            _parse_interface(sections[key]),
            sections[f"{direction} source"] + "\n",
            sections[f"{direction} answer"] + "\n",
        )
    return out


def load_bundle(folder: Path, expected_sha256: str, oneshot: bool) -> PromptBundle:
    """Loads the texts of an arm, if the SHA-256 of the files used is the expected one.

    Args:
        folder: Folder of the texts.
        expected_sha256: Approved SHA-256 (``bundle_sha256``).
        oneshot: Whether the arm uses the synthetic examples (B2).

    Returns:
        The texts and their SHA-256.

    Raises:
        ValueError: If a file is missing or the SHA-256 differs (the caller turns it into a
            ``ConfigError``).
    """
    names = BASE_FILES + ((ONESHOT_FILE,) if oneshot else ())
    for name in names:
        if not (folder / name).is_file():
            raise ValueError(f"missing translation prompt {folder / name}")
    actual = bundle_sha256(folder, names)
    if actual != expected_sha256:
        raise ValueError(f"{folder}: sha256 {actual} != {expected_sha256} (approved texts)")

    def read(name: str) -> str:
        """Returns the text of a file of the folder."""
        return (folder / name).read_text(encoding="utf-8")

    return PromptBundle(
        system=read("system.txt").strip(),
        user=read("user.txt"),
        parts=parse_sections(read("parts.txt")),
        examples=_parse_examples(read(ONESHOT_FILE)) if oneshot else None,
        sha256=actual,
    )


def _names(names: Sequence[str]) -> str:
    """Returns the names in backticks, separated by commas."""
    return ", ".join(f"`{n}`" for n in names)


def _lines(items: Sequence[str]) -> str:
    """Returns the items in backticks, one per indented line."""
    return NL.join(f"  `{x}`" for x in items)


def render_interface(
    iface: Interface, target: Language, parts: dict[str, str], keep: Keep | None = None
) -> str:
    """Returns the interface requirements, one line per requirement (sentences of ``parts.txt``).

    Args:
        iface: Expected descriptor.
        target: Target language.
        parts: Sections of ``parts.txt``.
        keep: Signatures and import lines of the original to keep (way back of T2.3 only).

    Returns:
        The requirements joined by newlines.
    """
    target = Language(target)
    lines = []
    if iface.functions:
        key = "functions_java" if target is Language.JAVA else "functions"
        lines.append(parts[key].replace("{names}", _names(iface.functions)))
    for cname, methods in iface.classes:
        if methods:
            line = parts["class"].replace("{methods}", _names(methods))
        else:
            line = parts["class_no_methods"]
        lines.append(line.replace("{class}", cname))
    if iface.functions or iface.classes:
        lines.append(parts["no_other_class"])
    if keep is not None and keep.signatures:
        lines.append(parts["keep_signatures"].replace("{lines}", _lines(keep.signatures)))
    if keep is not None and keep.imports:
        lines.append(parts["keep_imports"].replace("{lines}", _lines(keep.imports)))
    if iface.program:
        lines.append(parts["toplevel"])
        extra = parts.get(f"toplevel_{target.value}")
        if extra:
            lines.append(extra)
    else:
        lines.append(parts["no_toplevel"])
    return "\n".join(lines)


def render_notes(source: Language, target: Language, parts: dict[str, str]) -> str:
    """Returns the notes of the source and target languages (constraints of the languages).

    Args:
        source: Source language.
        target: Target language.
        parts: Sections of ``parts.txt``.

    Returns:
        The non-empty notes joined by newlines.
    """
    return "\n".join(
        parts[k]
        for k in (f"source_{Language(source).value}", f"target_{Language(target).value}")
        if parts.get(k)
    )


def user_message(
    bundle: PromptBundle,
    code: str,
    source: Language,
    target: Language,
    iface: Interface,
    keep: Keep | None = None,
) -> str:
    """Returns the translation request.

    The code is inserted last, so a ``{{ ... }}`` inside the code is never replaced.

    Args:
        bundle: Texts of the arm.
        code: Code to translate.
        source: Source language.
        target: Target language.
        iface: Expected descriptor.
        keep: What to keep of the original (way back of T2.3 only).

    Returns:
        The text of the request.
    """
    source, target = Language(source), Language(target)
    text = (
        bundle.user.replace("{{ language }}", LANGUAGE_NAMES[source])
        .replace("{{ target_language }}", LANGUAGE_NAMES[target])
        .replace("{{ tag }}", source.value)
        .replace("{{ target_tag }}", target.value)
        .replace("{{ interface }}", render_interface(iface, target, bundle.parts, keep))
        .replace("{{ notes }}", render_notes(source, target, bundle.parts))
    )
    return text.replace("{{ code }}", code.rstrip("\n"))


def fenced(code: str, lang: Language) -> str:
    """Returns ``code`` in a fenced block tagged with the language."""
    return f"```{Language(lang).value}\n{code.rstrip(chr(10))}\n```"


def conversation(
    bundle: PromptBundle,
    code: str,
    source: Language,
    target: Language,
    iface: Interface,
    keep: Keep | None = None,
) -> list[dict[str, str]]:
    """Returns the messages of the first call: system, example (B2 only), request.

    Args:
        bundle: Texts of the arm.
        code: Code to translate.
        source: Source language.
        target: Target language.
        iface: Expected descriptor.
        keep: What to keep of the original (way back of T2.3 only).

    Returns:
        The conversation, as chat messages.
    """
    msgs = [{"role": "system", "content": bundle.system}]
    if bundle.examples is not None:
        ex = bundle.examples.get((Language(source), Language(target)))
        if ex is not None:
            msgs.append(
                {
                    "role": "user",
                    "content": user_message(bundle, ex.source, source, target, ex.interface),
                }
            )
            msgs.append({"role": "assistant", "content": fenced(ex.answer, target)})
    msgs.append(
        {"role": "user", "content": user_message(bundle, code, source, target, iface, keep)}
    )
    return msgs


def repair_message(
    bundle: PromptBundle,
    defects: Sequence[str],
    result: Check | None,
    target: Language,
    kept: KeptCheck | None = None,
) -> str:
    """Returns the message of the repair turn (B3), built only from the static defects found.

    Args:
        bundle: Texts of the arm.
        defects: Defects of the first answer.
        result: Result of ``check`` on the first answer, or ``None``.
        target: Target language.
        kept: Result of ``check_kept`` on the first answer, or ``None``.

    Returns:
        The text of the message, one line per defect between an introduction and a closing.
    """
    target = Language(target)
    p = bundle.parts
    lines = [p["repair_intro"]]
    for d in defects:
        line = p[f"repair_{d}"]
        if result is not None:
            if d == ENTRY_WRAPPED:
                line = line.replace("{names}", _names(result.wrapped))
            elif d == ENTRY_RENAMED:
                pairs = ", ".join(f"`{new}` must be `{old}`" for old, new in result.renamed.items())
                line = line.replace("{pairs}", pairs)
            elif d == ENTRY_MISSING:
                line = line.replace("{names}", _names(result.missing))
            elif d == CLASS_MISSING:
                line = line.replace("{names}", _names(result.missing_classes))
            elif d == EXTRA_CLASS:
                line = line.replace("{names}", _names(result.extra_classes))
        if kept is not None:
            if d == SIGNATURE_CHANGED:
                line = line.replace("{names}", _names(kept.signatures))
            elif d == IMPORT_MISSING:
                line = line.replace("{names}", _names(kept.imports))
        lines.append(line)
    lines.append(p["repair_outro"])
    text = "\n".join(lines)
    return text.replace("{target_tag}", target.value).replace("{target}", LANGUAGE_NAMES[target])


@dataclass(frozen=True)
class Job:
    """One translation to do.

    Attributes:
        code: Code to translate.
        source: Source language.
        target: Target language.
        expected: Expected descriptor.
        keep: What to keep of the original (way back of T2.3 only), or ``None``.
    """

    code: str
    source: Language
    target: Language
    expected: Interface
    keep: Keep | None = None


@dataclass
class Leg:
    """Outcome of one translation step (forward, backward or one-way).

    Attributes:
        code: Code chosen with step 1 of rule D4 (``select``), or ``None`` if there is none.
        text: Raw answer that ``code`` comes from.
        new_tokens: New tokens of the answer kept.
        truncated: Whether the answer kept reached ``max_new_tokens``.
        defects: Static defects of the answer kept (``extract_fail`` if ``code`` is ``None``).
        first_defects: Defects of the first answer (equal to ``defects`` without repair).
        repair_used: Whether there was a repair turn.
        repair_accepted: Whether the answer kept is the one of the repair turn.
        check: Result of ``check`` on the answer kept, if any.
        kept: Result of ``check_kept`` on the answer kept, if any.
    """

    code: str | None
    text: str
    new_tokens: int
    truncated: bool
    defects: tuple[str, ...]
    first_defects: tuple[str, ...] = ()
    repair_used: bool = False
    repair_accepted: bool = False
    check: Check | None = field(default=None, repr=False)
    kept: KeptCheck | None = field(default=None, repr=False)

    def detail(self, prefix: str) -> dict[str, Any]:
        """Returns the fields for the ``detail`` of the attack (no code, diagnostics only).

        Args:
            prefix: Prefix of the keys (for example ``"forward_"``).

        Returns:
            New tokens, truncation, defects, first defects and the two repair flags.
        """
        return {
            f"{prefix}new_tokens": self.new_tokens,
            f"{prefix}truncated": self.truncated,
            f"{prefix}defects": list(self.defects),
            f"{prefix}first_defects": list(self.first_defects),
            f"{prefix}repair_used": self.repair_used,
            f"{prefix}repair_accepted": self.repair_accepted,
        }


def _assess(
    text: str, truncated: bool, job: Job, select: Select, parsers: ParserService
) -> tuple[str | None, tuple[str, ...], Check | None, KeptCheck | None]:
    """Returns the code of an answer and its static defects.

    A syntax error stops the checks: the imports and signatures of the original are checked only
    when the code parses and the job has something to keep.

    Args:
        text: Answer of the LLM.
        truncated: Whether the answer reached ``max_new_tokens``.
        job: Translation job.
        select: Code chooser (step 1 of rule D4).
        parsers: Tree-sitter parsers.

    Returns:
        The code (or ``None``), the defects, the result of ``check`` and the result of
        ``check_kept`` (each ``None`` when not computed).
    """
    code = select(text, job.target)
    if code is None:
        return None, ((TRUNCATED,) if truncated else ()) + (EXTRACT_FAIL,), None, None
    result = check(code, job.target, job.expected, truncated=truncated, parsers=parsers)
    if result.found is None or not job.keep:
        return code, result.defects, result, None
    kept = check_kept(code, job.target, job.keep, parsers)
    return code, merge_defects(result.defects, kept.defects), result, kept


FATAL = frozenset({EXTRACT_FAIL, TRUNCATED, SYNTAX_ERROR})


def _better(new: tuple[str, ...], old: tuple[str, ...]) -> bool:
    """Decides whether the repaired answer replaces the first one.

    The rule comes from the translation decision log (entry «TR»). The repaired answer is kept
    only if:

    1. it has **strictly fewer** defects than the first one;
    2. it **adds no fatal defect**: its fatal defects (``extract_fail``, ``truncated``,
       ``syntax_error``) are all already in the first answer.

    Args:
        new: Defects of the repaired answer.
        old: Defects of the first answer.

    Returns:
        ``True`` if the repaired answer is kept.
    """
    return len(new) < len(old) and (set(new) & FATAL) <= (set(old) & FATAL)


def translate_many(
    generate: Generate,
    select: Select,
    bundle: PromptBundle,
    jobs: Sequence[Job],
    *,
    repair: bool = False,
    parsers: ParserService | None = None,
) -> list[Leg]:
    """Translates ``jobs`` in one batch, with an optional repair turn in a second batch.

    With ``repair``, only the answers with at least one static defect get a repair turn, and the
    repaired answer is kept only under the rule of ``_better``.

    Args:
        generate: Function that sends a batch of conversations to the LLM.
        select: Code chooser (step 1 of rule D4).
        bundle: Texts of the arm.
        jobs: Translations to do.
        repair: Whether to run the repair turn (arm B3).
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        One step outcome per job, in order.
    """
    parsers = parsers or default_parsers()
    convs = [conversation(bundle, j.code, j.source, j.target, j.expected, j.keep) for j in jobs]
    first = list(generate(convs)) if jobs else []
    legs: list[Leg] = []
    for job, c in zip(jobs, first, strict=True):
        code, defects, result, kept = _assess(c.text, c.truncated, job, select, parsers)
        legs.append(
            Leg(code, c.text, c.new_tokens, c.truncated, defects, defects, check=result, kept=kept)
        )
    if not repair:
        return legs
    todo = [i for i, leg in enumerate(legs) if leg.defects]
    if not todo:
        return legs
    repair_convs = []
    for i in todo:
        leg = legs[i]
        repair_convs.append(
            convs[i]
            + [
                {"role": "assistant", "content": leg.text},
                {
                    "role": "user",
                    "content": repair_message(
                        bundle, leg.defects, leg.check, jobs[i].target, leg.kept
                    ),
                },
            ]
        )
    second = list(generate(repair_convs))
    for i, c in zip(todo, second, strict=True):
        leg = legs[i]
        leg.repair_used = True
        code, defects, result, kept = _assess(c.text, c.truncated, jobs[i], select, parsers)
        if _better(defects, leg.defects):
            legs[i] = Leg(
                code,
                c.text,
                c.new_tokens,
                c.truncated,
                defects,
                leg.first_defects,
                repair_used=True,
                repair_accepted=True,
                check=result,
                kept=kept,
            )
    return legs


REPAIRABLE = (
    EXTRACT_FAIL, TRUNCATED, SYNTAX_ERROR, ENTRY_WRAPPED, ENTRY_RENAMED, ENTRY_MISSING,
    CLASS_MISSING, EXTRA_CLASS, STRAY_TOPLEVEL, SIGNATURE_CHANGED, IMPORT_MISSING,
)  # fmt: skip
