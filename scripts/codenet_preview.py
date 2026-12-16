"""Preview of the CodeNet prompts to approve (Milestone 9). Login node, no job.

Usage (with bench-core, after ``codenet_select.py finalize``):
    python scripts/codenet_preview.py [--pid p02547]

It prints:
1. the 4 CodeNet templates (``configs/prompt/user/codenet_<lang>.j2``) line by line, with the
   invisible characters made explicit (``·`` trailing space, ``⇥`` tab, ``⏎`` end of line);
2. for the 250 selected problems: how many have formulas, tables, ``<pre>`` blocks, images and
   non-English characters after the conversion;
3. a real selected problem (with formulas and, if there is one, a table), with a fragment of the
   original HTML next to the converted text, and the full user message for each language.

The templates were approved by the user on 13 October 2026 and are in ``configs/prompt/user/``
(folder of the approved texts, whose hashes enter the manifests).

Attributes:
    TEMPLATES: Folder of the user templates, relative to the repository.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from bench.config.builder import load_experiment, repo_root
from bench.data.codenet import describe
from bench.domain.enums import Language
from bench.generation.prompt_builder import load_system_prompt

TEMPLATES = Path("configs") / "prompt" / "user"


def _visible(line: str) -> str:
    """Makes trailing spaces, tabs and the end of the line visible.

    Args:
        line: Line of a template.

    Returns:
        The line with ``·`` for each trailing space, ``⇥`` for tabs and a final ``⏎``.
    """
    stripped = line.rstrip(" ")
    return (stripped + "·" * (len(line) - len(stripped))).replace("\t", "⇥") + "⏎"


def _fragment(html: str, pattern: str, width: int = 400) -> str | None:
    """Returns a fragment of the HTML around the first match of a pattern.

    Args:
        html: HTML of the problem.
        pattern: Regular expression, matched without case.
        width: Length of the fragment; it starts 50 characters before the match.

    Returns:
        The fragment, or ``None`` if there is no match.
    """
    match = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
    if match is None:
        return None
    start = max(0, match.start() - 50)
    return html[start : start + width]


def main() -> int:
    """Prints the templates, the statistics of the conversion and a real example.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pid", default=None, help="problema da mostrare (default: automatico)")
    args = parser.parse_args()
    cfg = load_experiment(["paths=cluster", "stage=prepare_data"])
    spec = cfg.datasets["codenet"]
    templates = repo_root() / TEMPLATES
    env = Environment(
        loader=FileSystemLoader(str(templates)),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=False,
    )
    out = sys.stdout.write

    out("##### 1. template di CodeNet (configs/prompt/user), riga per riga\n")
    for lang in Language:
        path = templates / f"codenet_{lang}.j2"
        out(f"\n--- {path.name}\n")
        for i, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
            out(f"{i:>2} | {_visible(line)}\n")
    out("\nsystem prompt (fisso, uguale per tutti i livelli):\n")
    out(load_system_prompt(cfg.prompt) + "\n")

    selected = yaml.safe_load(spec.file("selected").read_text(encoding="utf-8"))
    pids = [p["problem_key"].split("/", 1)[1] for p in selected["problems"]]
    html = {
        p: (spec.dirs["problem_descriptions"] / f"{p}.html").read_text(
            encoding="utf-8", errors="replace"
        )
        for p in pids
    }
    desc = {p: describe(h) for p, h in html.items()}

    out("\n##### 2. conversione sui problemi selezionati\n")
    n_pre = sum(1 for p in pids if "```" in desc[p].text)
    out(f"problems: {len(pids)}\n")
    out(f"with math (TeX $...$ or <var>): {sum(desc[p].has_math for p in pids)}\n")
    out(f"with tables: {sum(desc[p].has_table for p in pids)}\n")
    out(f"with <pre> blocks: {n_pre}\n")
    out(f"with images: {sum(desc[p].n_images > 0 for p in pids)}\n")
    out(f"with Japanese characters after conversion: {sum(desc[p].has_japanese for p in pids)}\n")
    bilingual = sum(1 for p in pids if re.search(r"class=[\"']lang-en", html[p]))
    out(f"AtCoder bilingual pages (only span.lang-en kept): {bilingual}\n")
    non_ascii = sorted({ch for p in pids for ch in desc[p].text if not ch.isascii()}, key=ord)
    out(f"non-ASCII characters left in the texts: {''.join(non_ascii)[:200]!r}\n")

    pid = args.pid or next(
        (p for p in pids if desc[p].has_math and desc[p].has_table),
        next((p for p in pids if desc[p].has_math), pids[0]),
    )
    out(f"\n##### 3. esempio reale: {pid}\n")
    for label, pattern in (("formula", r"<var>|\$|\\\("), ("tabella", r"<table")):
        frag = _fragment(html[pid], pattern)
        if frag is not None:
            out(f"\nHTML originale ({label}, frammento):\n{frag}\n")
    out(f"\ntesto convertito (inserito parola per parola nel template):\n{desc[pid].text}\n")
    for lang in Language:
        user = env.get_template(f"codenet_{lang}.j2").render(prompt=desc[pid].text)
        out(f"\n--- messaggio utente, {lang}\n{user}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
