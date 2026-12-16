"""T1.3 comments: (a) removal, (b) insertion (SPEC §12; ADR-012).

Decisions of the user of 16 October 2026.

**(a) Removal** of the comment nodes of tree-sitter (``COMMENT_TYPES``): a line that contains
only the comment disappears; an end-of-line comment is removed with the spaces before it; a
comment in the middle of the code becomes a space. Python docstrings **stay** (they are strings,
SPEC §12): declared deviation.

**(b) Insertion:** ``max(1, round(density × code lines))`` comments (``density`` = 1/3 by
default, in the hash of the parameters), at points chosen with the seed of the attack among the
points before the statements (``statement_sites``), with the line syntax and the indentation of
the language. The texts come from the pool of human comments of the language (stage
``attack_pools``). For each sample ``n_comments`` and ``added_token_fraction`` are saved (added
tokens / tokens of the original code, token = ``\\w+`` or a non-space character).
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome, tool_error
from bench.attacks.t1.common import LINE_COMMENT, byte_to_char, insert_line, statement_sites
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.lang.line_counter import code_rows
from bench.lang.parsers import COMMENT_TYPES, iter_nodes
from bench.registry import ATTACKS

_TOKEN = re.compile(r"\w+|\S")


def count_tokens(text: str) -> int:
    """Counts the tokens for ``added_token_fraction``: runs of word characters or single symbols.

    Args:
        text: Text.

    Returns:
        The number of tokens.
    """
    return len(_TOKEN.findall(text))


def remove_comments(code: str, language: Language, parsers: Any) -> tuple[str, int]:
    """Removes the comments from the code.

    Args:
        code: Code.
        language: Language.
        parsers: Parser service.

    Returns:
        The code without comments and the number of removed comments.
    """
    root = parsers.parse(code, Language(language)).root_node
    to_char = byte_to_char(code)
    spans = sorted(
        ((to_char[n.start_byte], to_char[n.end_byte]) for n in iter_nodes(root)
         if n.type in COMMENT_TYPES),
        reverse=True,
    )  # fmt: skip
    out = code
    for start, end in spans:
        line_start = out.rfind("\n", 0, start) + 1
        line_end = out.find("\n", end)
        line_end = len(out) if line_end < 0 else line_end
        before, after = out[line_start:start], out[end:line_end]
        if not before.strip() and not after.strip():
            out = out[:line_start] + out[min(line_end + 1, len(out)) :]
        elif not after.strip():
            out = out[: line_start + len(before.rstrip())] + out[line_end:]
        else:
            pad = "" if (before.endswith((" ", "\t")) or after.startswith((" ", "\t"))) else " "
            out = out[:start] + pad + out[end:]
    return out, len(spans)


@ATTACKS.register("T1.3")
class CommentsAttack(Attack):
    """T1.3: ``mode=remove`` or ``mode=insert`` (with ``density``)."""

    attack_id: ClassVar[str] = "T1.3"
    group: ClassVar[str] = "T1"
    needs_pools: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: ``mode`` and, for ``insert``, ``density``.

        Raises:
            ConfigError: If ``mode`` is not ``remove`` or ``insert``, or ``density`` is not in
                (0, 1].
        """
        super().__init__(params)
        mode = self.params.get("mode")
        if mode not in ("remove", "insert"):
            raise ConfigError(f"T1.3: mode must be remove or insert, got {mode!r}")
        if mode == "insert" and not 0 < float(self.params.get("density", 0)) <= 1:
            raise ConfigError("T1.3 insert: density must be in (0, 1]")

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Removes or inserts comments in a sample.

        Args:
            code: Code of the sample.
            language: Language.
            ctx: Context of the attack (parsers, seeded generator, pools, problem).

        Returns:
            The outcome; ``TOOL_ERROR`` with the original code if the attacked code no longer
            parses while the original did.
        """
        lang = Language(language)
        had_error = ctx.parsers.has_error(code, lang)
        if self.params["mode"] == "remove":
            new, n = remove_comments(code, lang, ctx.parsers)
            detail: dict[str, Any] = {"n_removed": n}
        else:
            new, detail = self._insert(code, lang, ctx)
        if not had_error and ctx.parsers.has_error(new, lang):
            return tool_error(code, "the attacked code no longer parses", detail)
        return outcome(code, new, detail)

    def _insert(self, code: str, lang: Language, ctx: AttackContext) -> tuple[str, dict[str, Any]]:
        """Inserts comments from the pool before statements chosen with the seed.

        The insertions go from the bottom up, so the offsets of the earlier points stay valid.

        Args:
            code: Code of the sample.
            lang: Language.
            ctx: Context of the attack.

        Returns:
            The new code and the details (counts and ``added_token_fraction``).

        Raises:
            ConfigError: If the comment pool is empty.
        """
        if not ctx.pools.comments:
            raise ConfigError("T1.3 insert: empty comment pool (run stage attack_pools)")
        root = ctx.parsers.parse(code, lang).root_node
        n_lines = len(code_rows(root, lang))
        wanted = max(1, round(float(self.params["density"]) * n_lines))
        sites = statement_sites(code, lang, ctx.parsers)
        chosen = sorted(ctx.rng.sample(range(len(sites)), min(wanted, len(sites))))
        texts = [ctx.rng.choice(ctx.pools.comments) for _ in chosen]
        new = code
        added = 0
        for index, text in sorted(zip(chosen, texts, strict=True), reverse=True):
            line = f"{LINE_COMMENT[lang]} {text}"
            new = insert_line(new, sites[index], line)
            added += count_tokens(line)
        original = count_tokens(code)
        return new, {
            "n_comments": len(chosen),
            "n_wanted": wanted,
            "n_sites": len(sites),
            "n_code_lines": n_lines,
            "added_tokens": added,
            "added_token_fraction": round(added / original, 6) if original else None,
        }
