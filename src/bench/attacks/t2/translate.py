"""Contratto di traduzione (decision log «TR», opzione B): prompt, lotti, turno di correzione.

Un solo modulo per **T2.3** (andata e ritorno) e per la **sola andata di M6**. Una chiamata di
traduzione riceve il codice, i due linguaggi e il **descrittore atteso**
(:class:`~bench.attacks.t2.contract.Interface`):

- all'andata e nella sola andata è il descrittore del codice sorgente;
- al ritorno di T2.3 è il descrittore dell'**originale**, così il ritorno sa che cosa ricostruire.

Il testo è lo stesso nei tre casi: la richiesta di andata JS → Python di T2.3 è identica a quella
della sola andata JS → Python, e M6 riusa l'intermedio salvato.

**Testi** (cartella ``configs/prompt/attacks/translate_b/``, bloccati da un solo SHA-256 sui file
usati, :func:`bundle_sha256`):

- ``system.txt``: system prompt;
- ``user.txt``: richiesta, con i segnaposto ``{{ language }}``, ``{{ target_language }}``,
  ``{{ tag }}``, ``{{ target_tag }}``, ``{{ interface }}``, ``{{ notes }}`` e ``{{ code }}``;
- ``parts.txt``: frasi del descrittore, note per linguaggio [L] e frasi del turno di correzione;
- ``oneshot.txt`` (solo B2): un esempio sintetico per direzione, scritto a mano.

**Bracci del pilota**: B1 = ``oneshot=False``; B2 = ``oneshot=True``; B3 = il migliore dei due con
``repair=True`` (un solo turno di correzione per passo, solo se un controllo statico fallisce).

I controlli statici (:func:`~bench.attacks.t2.contract.check`) guardano solo il codice: mai i test,
mai il problema, mai il metodo di watermarking. Il modulo non importa né l'LLM né l'estrattore:
li riceve da chi chiama (``generate`` e ``select``), così si prova senza GPU.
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
# Difetto in più, solo per il turno di correzione: nessun blocco di codice estratto.
EXTRACT_FAIL = "extract_fail"
NL = chr(10)
_HEADER = re.compile(r"^\[([a-z_]+(?:->[a-z_]+)?(?: [a-z]+)?)\]$")


class _Completion(Protocol):
    text: str
    new_tokens: int
    truncated: bool


Generate = Callable[[Sequence[list[dict[str, str]]]], Sequence[_Completion]]
Select = Callable[[str, Language], "str | None"]


# ------------------------------------------------------------------------------------- testi


def bundle_sha256(folder: Path, names: Sequence[str]) -> str:
    """SHA-256 dei file ``names`` di ``folder``: nome e byte di ciascuno, in ordine di nome."""
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(name.encode("utf-8") + b"\0")
        h.update((folder / name).read_bytes() + b"\0")
    return h.hexdigest()


def parse_sections(text: str) -> dict[str, str]:
    """Sezioni ``[chiave]`` di un file di testi; il contenuto perde le righe vuote finali."""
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
    """Esempio sintetico di B2 per una direzione."""

    interface: Interface
    source: str
    answer: str


@dataclass(frozen=True)
class PromptBundle:
    """Testi di un braccio (B1, o B2 con ``examples``) e loro SHA-256."""

    system: str
    user: str
    parts: dict[str, str]
    examples: dict[tuple[Language, Language], Example] | None
    sha256: str


def _parse_interface(text: str) -> Interface:
    functions: tuple[str, ...] = ()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "functions":
            functions = tuple(v.strip() for v in value.split(",") if v.strip())
    return Interface(functions=functions)


def _parse_examples(text: str) -> dict[tuple[Language, Language], Example]:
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
    """Testi del braccio, se lo SHA-256 dei file usati è quello atteso.

    Raises:
        ValueError: file mancante o SHA-256 diverso (chi chiama lo trasforma in ``ConfigError``).
    """
    names = BASE_FILES + ((ONESHOT_FILE,) if oneshot else ())
    for name in names:
        if not (folder / name).is_file():
            raise ValueError(f"missing translation prompt {folder / name}")
    actual = bundle_sha256(folder, names)
    if actual != expected_sha256:
        raise ValueError(f"{folder}: sha256 {actual} != {expected_sha256} (approved texts)")

    def read(name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    return PromptBundle(
        system=read("system.txt").strip(),
        user=read("user.txt"),
        parts=parse_sections(read("parts.txt")),
        examples=_parse_examples(read(ONESHOT_FILE)) if oneshot else None,
        sha256=actual,
    )


# ------------------------------------------------------------------------------ richiesta


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _lines(items: Sequence[str]) -> str:
    return NL.join(f"  `{x}`" for x in items)


def render_interface(
    iface: Interface, target: Language, parts: dict[str, str], keep: Keep | None = None
) -> str:
    """Requisiti d'interfaccia, una riga per requisito (frasi di ``parts.txt``).

    ``keep`` (solo al ritorno di T2.3): firme e righe di import dell'originale da conservare.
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
    """Note del linguaggio di partenza e di quello d'arrivo [L]."""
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
    """Richiesta di traduzione. Il codice si inserisce per ultimo: un ``{{ ... }}`` dentro il
    codice non viene mai sostituito."""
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
    return f"```{Language(lang).value}\n{code.rstrip(chr(10))}\n```"


def conversation(
    bundle: PromptBundle,
    code: str,
    source: Language,
    target: Language,
    iface: Interface,
    keep: Keep | None = None,
) -> list[dict[str, str]]:
    """Messaggi della prima chiamata: system, (esempio di B2), richiesta."""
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
    """Messaggio del turno di correzione (B3), costruito solo dai difetti statici trovati."""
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


# --------------------------------------------------------------------------------- lotti


@dataclass(frozen=True)
class Job:
    """Una traduzione da fare: codice, linguaggi, descrittore atteso e (solo al ritorno di T2.3)
    che cosa conservare dell'originale."""

    code: str
    source: Language
    target: Language
    expected: Interface
    keep: Keep | None = None


@dataclass
class Leg:
    """Esito di un passo di traduzione (andata, ritorno o sola andata).

    Attributes:
        code: codice scelto con il passo 1 di D4 (``select``), ``None`` se nessuno.
        text: risposta grezza da cui viene ``code``.
        new_tokens, truncated: della risposta tenuta.
        defects: difetti statici della risposta tenuta (``extract_fail`` se ``code`` è ``None``).
        first_defects: difetti della prima risposta (uguali a ``defects`` senza correzione).
        repair_used: c'è stato il turno di correzione.
        repair_accepted: la risposta tenuta è quella del turno di correzione.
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
        """Campi per il ``detail`` dell'attacco (nessun codice, solo diagnostica)."""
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
    code = select(text, job.target)
    if code is None:
        return None, ((TRUNCATED,) if truncated else ()) + (EXTRACT_FAIL,), None, None
    result = check(code, job.target, job.expected, truncated=truncated, parsers=parsers)
    if result.found is None or not job.keep:  # sintassi non valida: niente altri controlli
        return code, result.defects, result, None
    kept = check_kept(code, job.target, job.keep, parsers)
    return code, merge_defects(result.defects, kept.defects), result, kept


# Difetti fatali: il turno di correzione non deve mai introdurne di nuovi (guardia di Simone).
FATAL = frozenset({EXTRACT_FAIL, TRUNCATED, SYNTAX_ERROR})


def _better(new: tuple[str, ...], old: tuple[str, ...]) -> bool:
    """Si tiene la risposta corretta solo se (regola approvata da Simone, decision log «TR»):

    1. ha **strettamente meno** difetti della prima;
    2. **non introduce e non peggiora difetti fatali**: i suoi difetti fatali (``extract_fail``,
       ``truncated``, ``syntax_error``) sono tutti già presenti nella prima risposta.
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
    """Traduce ``jobs`` in un lotto; con ``repair`` fa un turno di correzione, in un secondo lotto,
    per le sole risposte con almeno un difetto statico."""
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


# Nomi dei difetti che il turno di correzione sa descrivere (tutti quelli di ``check``).
REPAIRABLE = (
    EXTRACT_FAIL, TRUNCATED, SYNTAX_ERROR, ENTRY_WRAPPED, ENTRY_RENAMED, ENTRY_MISSING,
    CLASS_MISSING, EXTRA_CLASS, STRAY_TOPLEVEL, SIGNATURE_CHANGED, IMPORT_MISSING,
)  # fmt: skip
