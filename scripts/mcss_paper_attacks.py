"""Attacks of Table 5 of the MCSS paper on the CodeNet selection (criterion (a) of P2).

PIPELINE is ``PIPELINE_metodo.md``, the specification of the MultiMark library, and P2 one of its
phases; this is point 3 of its §4.4. T1.4 is the renaming attack of the benchmark
(``bench.attacks.t1.rename``). For every file of the selection (``mcss_selftest_eel_<c>.jsonl`` of
``scripts/select_mcss_selftest.py``, 32–39 bit band) and for every key (``--keys``, default 1):

1. 24-bit message and key from the seeds ``derive_seed(global_seed, "mcss-paper-attacks-msg" |
   "mcss-paper-attacks-key", sample_id, k)``, equal for the two profiles (paired comparison);
2. embedding with the ``mcss`` profile and with the ``multimark`` profile of the benchmark
   (``profiles``: the same native fields as the adapters ``McssAdapter`` and ``MultimarkAdapter``,
   checked by ``tests/unit/test_mcss_paper_attacks.py``);
3. attack ``--attack`` on the marked code (Table 5, p. 8), with the seed ``derive_seed(global_seed,
   <attack>, sample_id, k)``:

   - ``none``;
   - ``rename<r>``, r ∈ {2, 4, 8, 16}: r site variables of the names channel (all of them if fewer),
     chosen at random, renamed consistently with a random name of the T1.4 pool (``--names-pool``,
     ``data/attack_pools/python.json``: realistic attacker, the style is whatever comes) that is not
     already a word of the file, a reserved word or a builtin;
   - ``rename<r>_lower``: as above with a random lowercase word of 5–8 letters (one segment only:
     for V1 every renaming becomes an erasure). The two readings are a decision of the user of 23
     November 2026 and are reported side by side;
   - ``invert_<channel>`` for the 8 channels of MCSS (Table 2): all the sites of the channel in the
     opposite form (the unwritable sites stay);
   - ``table5``: all the attacks above. The summary is Table 5 per profile, with the expected
     orderings on ``mcss`` (§4.4 point 3: no-attack 100%; ``rename 2`` and ``rename 4`` ≥ 95%;
     ``rename 8`` < 10%; ``rename 16`` ≈ 0, that is ≤ 2%; recovery not increasing in r;
     ``operand_order`` the worst channel and ``none_check`` the best, ties allowed) for the two
     readings of the renaming, and which of the two comes closer to the trend of the paper (more
     orderings respected, then smaller total gap from the limits);
4. detection with the expected message (``N_reg = 1``) and open decoding (Theorem 5.2 of MCSS:
   erasures only).

Summary per profile, with 95% Wilson intervals:

- embedding statuses (``OK``, ``PARTIAL``, ``FAILED`` with the reasons);
- ``message_accuracy``: open decoding equal to the message, on all the cases, as in the paper (a
  failed embedding counts as a message not recovered);
- files with **all the B positions covered** (at least one vote per position after the attack) and
  ``message_accuracy`` on those files;
- **wrong messages** (decoding succeeded but differs from the message) and **ambiguous cases**
  (several solutions; also ``inconsistent``, no solution), on all the cases and on those with N ≥ B;
- mean ``bit_accuracy`` (``bits_correct / 24``, decision L of §7).

With ``--attack none`` the outcome of criterion (a) of P2 (v1.2.5) is also written:

- ``mcss``: ``message_accuracy`` = 1.00 on all the files;
- ``multimark``: ``message_accuracy`` = 1.00 on the files with all the positions covered and 0 wrong
  messages on all of them; the fraction of files with N ≥ B and ambiguous decoding is only reported.

It runs in the **posthoc** environment (Python >= 3.9, standard library and ``bench_contracts``),
with the library imported from ``build/patched/multimark`` (``--library``); the copy must come from
the submodule commit (``.source_commit``), otherwise the script stops. ``--report`` and
``--records`` must not exist (logs are never overwritten).

Usage (``INV=$WMB/artifacts/_runs/diagnostics/inventory``)::

    <posthoc>/bin/python scripts/mcss_paper_attacks.py --attack none \\
        --selection $INV/mcss_selftest_eel_fb311767f65c.jsonl \\
        --report docs/milestone_logs/P2_mcss_paper_attacks_none.txt
    <posthoc>/bin/python scripts/mcss_paper_attacks.py --attack table5 --workers 8 \\
        --selection $INV/mcss_selftest_eel_fb311767f65c.jsonl \\
        --names-pool $WMB/artifacts/data/attack_pools/python.json \\
        --report docs/milestone_logs/P4_mcss_table5.txt

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    DEFAULT_LIBRARY: Patched copy of the MultiMark library imported by default.
    GLOBAL_SEED: ``global_seed`` of ``configs/config.yaml`` (``docs/cluster_info.md`` §10).
    METHODS: The two profiles compared.
    MESSAGE_BITS: Length of the message, in bits.
    Z95: 0.975 quantile of the standard normal.
    MSG_LABEL: ``derive_seed`` label of the message of a case.
    KEY_LABEL: ``derive_seed`` label of the key of a case.
    AttackFn: Common signature of the attacks: (marked code, config, key, attack seed, name pool of
        T1.4).
    RENAME_R: Numbers of renamed variables of Table 5.
    MCSS_CHANNELS: The 8 structural channels of MCSS (Table 2, p. 5;
        ``multimark.channels.CHANNELS[:8]``).
    LOWER: Letters of the lowercase names of ``rename<r>_lower``.
    ATTACKS: Attacks by name. Table 5 of MCSS (p. 8): ``rename r`` (r variables renamed at random;
        main reading with the names of the T1.4 pool, second reading with random lowercase words,
        decision of the user of 23 November 2026) and inversion of all the sites of a channel.
    TABLE5: Attacks of ``--attack table5``, in report order.
    NEEDS_NAMES: Attacks that need ``--names-pool``.
    EXISTS: Message of an output that already exists.
    PAIRS: Paired outcomes (mcss ok, multimark ok), in report order.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from bench_contracts import derive_seed

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIBRARY = REPO_ROOT / "build" / "patched" / "multimark"
GLOBAL_SEED = 20261001
METHODS = ("mcss", "multimark")
MESSAGE_BITS = 24
Z95 = 1.959963984540054
MSG_LABEL, KEY_LABEL = "mcss-paper-attacks-msg", "mcss-paper-attacks-key"


class AttackError(RuntimeError):
    """Invalid input, library not aligned, or output already present."""


def import_library(library: Path) -> Any:
    """Imports ``multimark`` from ``library`` before any other path.

    Args:
        library: Folder of the copy of the library.

    Raises:
        AttackError: If the folder is missing or the imported package comes from elsewhere.
    """
    library = library.resolve()
    if not (library / "multimark" / "__init__.py").is_file():
        raise AttackError(
            f"{library}/multimark not found: run bash scripts/apply_patches.sh multimark"
        )
    if str(library) not in sys.path:
        sys.path.insert(0, str(library))
    import multimark  # type: ignore[import-not-found]

    origin = Path(multimark.__file__).resolve().parent
    if origin != library / "multimark":
        raise AttackError(f"multimark imported from {origin}, expected {library / 'multimark'}")
    return multimark


def library_commit(library: Path) -> str:
    """Returns the commit of the copy.

    It is ``<library>.source_commit`` (``apply_patches.sh``) or, for a git checkout as
    ``third_party/multimark``, ``git rev-parse HEAD``.

    Args:
        library: Folder of the copy of the library.
    """
    marker = library.with_name(library.name + ".source_commit")
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    proc = subprocess.run(["git", "-C", str(library), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=False)  # fmt: skip
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def submodule_commit() -> str | None:
    """Returns the commit of ``third_party/multimark`` in the benchmark index (gitlink)."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--stage", "--", "third_party/multimark"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    for line in proc.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "160000":
            return parts[1]
    return None


def profiles() -> dict[str, Any]:
    """Returns the library configurations equal to the profiles of the benchmark adapters (§3.11).

    ``mcss`` = ``mcss_profile()``; ``multimark`` = ``multimark_base()`` with ``names_module_level =
    True`` (decision O, the only difference from the library default).
    """
    from multimark.config import mcss_profile, multimark_base  # type: ignore[import-not-found]

    return {
        "mcss": mcss_profile(),
        "multimark": dataclasses.replace(multimark_base(), names_module_level=True),
    }


AttackFn = Callable[[str, Any, int, int, Sequence[str]], str]
RENAME_R = (2, 4, 8, 16)
MCSS_CHANNELS = ("aug_assign", "compare_dir", "equality_dir", "list_comp", "ternary",
                 "operand_order", "empty_coll", "none_check")  # fmt: skip
LOWER = "abcdefghijklmnopqrstuvwxyz"


def attack_none(code: str, cfg: Any, key: int, seed: int, names: Sequence[str]) -> str:
    """Returns the code unchanged (column «no attack» of Table 5).

    Args:
        code: Marked code to attack.
        cfg: ``multimark.config.Config`` of the profile.
        key: Watermark key of the case.
        seed: ``derive_seed(global_seed, <attack>, sample_id, k)``, seed of the random choices.
        names: Name pool of T1.4 (empty for the attacks that do not use it).
    """
    return code


def _taken(code: str) -> set[str]:
    """Returns the words of the code plus keywords, soft keywords and builtins.

    Args:
        code: Code whose words cannot be used as new names.
    """
    import builtins
    import keyword
    import re

    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))
    return words | set(keyword.kwlist) | set(keyword.softkwlist) | set(dir(builtins))


def _pool_name(rng: Any, taken: set[str], names: Sequence[str]) -> str:
    """Returns a random name of the T1.4 pool (``data/attack_pools/python.json``) not already used.

    Args:
        rng: Random generator of the attack.
        taken: Names that cannot be used.
        names: Name pool of T1.4.

    Raises:
        AttackError: If the pool has no free name.
    """
    free = [n for n in names if n not in taken]
    if not free:
        raise AttackError("rename: the name pool has no free name (pass --names-pool)")
    return str(rng.choice(free))


def _lower_name(rng: Any, taken: set[str], names: Sequence[str]) -> str:
    """Returns a random lowercase word of 5–8 letters: one segment, a style V1 cannot read.

    Args:
        rng: Random generator of the attack.
        taken: Names that cannot be used.
        names: Unused; same signature as :func:`_pool_name`.
    """
    while True:
        word = "".join(rng.choice(LOWER) for _ in range(rng.randint(5, 8)))
        if word not in taken:
            return word


def rename_random(code: str, cfg: Any, key: int, seed: int, names: Sequence[str], r: int,
                  pick: Callable[[Any, set[str], Sequence[str]], str]) -> str:  # fmt: skip
    """Renames ``r`` site variables of the names channel (all if fewer than ``r``).

    They are chosen at random with the seed of the attack; ``pick`` gives the new name. The renaming
    is consistent (all the occurrences, ``multimark.rewrite.rename_variables``).

    Args:
        code: Marked code to attack.
        cfg: ``multimark.config.Config`` of the profile.
        key: Watermark key of the case.
        seed: ``derive_seed(global_seed, <attack>, sample_id, k)``, seed of the random choices.
        names: Name pool of T1.4 (empty for the attacks that do not use it).
        r: Number of variables to rename.
        pick: Function that gives a new name (:func:`_pool_name` or :func:`_lower_name`).
    """
    import random

    from multimark._astindex import AstIndex  # type: ignore[import-not-found]
    from multimark.layout import build_layout  # type: ignore[import-not-found]
    from multimark.rewrite import rename_variables  # type: ignore[import-not-found]

    index = AstIndex.from_code(code)
    sites = sorted({s.name.uid: s.name for s in build_layout(index, cfg, key).slots
                    if s.name is not None}.items())  # fmt: skip
    rng = random.Random(seed)
    chosen = [ns for _, ns in rng.sample(sites, min(r, len(sites)))]
    taken = _taken(code)
    renames = []
    for ns in chosen:
        new = pick(rng, taken, names)
        taken.add(new)
        renames.append((ns, new))
    out, _failed = rename_variables(code, index, renames)
    return str(out)


def invert_channel(code: str, cfg: Any, key: int, seed: int, names: Sequence[str],
                   channel: str) -> str:  # fmt: skip
    """Inverts the form of all the sites of ``channel`` (canonical ↔ alternative).

    The sites that cannot be written stay as they are.

    Args:
        code: Marked code to attack.
        cfg: ``multimark.config.Config`` of the profile.
        key: Watermark key of the case.
        seed: ``derive_seed(global_seed, <attack>, sample_id, k)``, seed of the random choices.
        names: Name pool of T1.4 (empty for the attacks that do not use it).
        channel: Structural channel to invert.
    """
    from multimark._astindex import AstIndex  # type: ignore[import-not-found]
    from multimark.layout import read_options  # type: ignore[import-not-found]
    from multimark.rewrite import WriteRequest, write_structural  # type: ignore[import-not-found]
    from multimark.sites import find_sites  # type: ignore[import-not-found]

    index = AstIndex.from_code(code)
    sites = [s for s in find_sites(index, read_options(cfg)) if s.channel == channel]
    out, _unwritable = write_structural(code, index, [WriteRequest(s, 1 - s.value) for s in sites])
    return str(out)


def _rename(r: int, pick: Callable[[Any, set[str], Sequence[str]], str]) -> AttackFn:
    """Returns the ``rename<r>`` attack with the given name picker.

    Args:
        r: Number of variables to rename.
        pick: Function that gives a new name.
    """
    def fn(code: str, cfg: Any, key: int, seed: int, names: Sequence[str]) -> str:
        """Runs :func:`rename_random` with the bound ``r`` and ``pick``."""
        return rename_random(code, cfg, key, seed, names, r, pick)

    return fn


def _invert(channel: str) -> AttackFn:
    """Returns the ``invert_<channel>`` attack.

    Args:
        channel: Structural channel to invert.
    """
    def fn(code: str, cfg: Any, key: int, seed: int, names: Sequence[str]) -> str:
        """Runs :func:`invert_channel` with the bound channel."""
        return invert_channel(code, cfg, key, seed, names, channel)

    return fn


ATTACKS: dict[str, AttackFn] = {"none": attack_none}
ATTACKS.update({f"rename{r}": _rename(r, _pool_name) for r in RENAME_R})
ATTACKS.update({f"rename{r}_lower": _rename(r, _lower_name) for r in RENAME_R})
ATTACKS.update({f"invert_{c}": _invert(c) for c in MCSS_CHANNELS})
TABLE5 = ("none", *(f"rename{r}" for r in RENAME_R), *(f"rename{r}_lower" for r in RENAME_R),
          *(f"invert_{c}" for c in MCSS_CHANNELS))  # fmt: skip
NEEDS_NAMES = tuple(f"rename{r}" for r in RENAME_R)


def case_seeds(global_seed: int, sample_id: str, k: int) -> tuple[list[int], int]:
    """Returns message (24 bits) and key of the case ``(sample_id, k)``, equal for the two profiles.

    Args:
        global_seed: Global seed of the cases.
        sample_id: ``sample_id`` of the file of the selection.
        k: Index of the key.
    """
    value = derive_seed(global_seed, MSG_LABEL, sample_id, k) % (2**MESSAGE_BITS)
    message = [int(b) for b in format(value, f"0{MESSAGE_BITS}b")]
    return message, derive_seed(global_seed, KEY_LABEL, sample_id, k)


def run_case(task: tuple[str, dict[str, Any], int, str, int, tuple[str, ...]]) -> dict[str, Any]:
    """Runs embedding, attack and detection of a file with one profile and one key.

    Args:
        task: Library folder, selection row (with ``_method``), key index, attack, global seed and
            name pool.

    Returns:
        The per-case record.
    """
    library, rec, k, attack, global_seed, names = task
    import_library(Path(library))
    from multimark._astindex import AstIndex  # type: ignore[import-not-found]
    from multimark.detect import detect  # type: ignore[import-not-found]
    from multimark.embed import embed  # type: ignore[import-not-found]
    from multimark.layout import build_layout, read_votes  # type: ignore[import-not-found]

    method = rec["_method"]
    cfg = profiles()[method]
    message, key = case_seeds(global_seed, rec["sample_id"], k)
    expected = "".join(map(str, message))
    out: dict[str, Any] = {
        "sample_id": rec["sample_id"], "problem_key": rec.get("problem_key"), "method": method,
        "attack": attack, "key_index": k, "expected_message": expected,
    }  # fmt: skip
    emb = embed(rec["code"], message, key, cfg)
    out.update(embed_status=emb.status, embed_reason=emb.reason,
               n_sites=emb.extra.get("n_sites"), skipped_sites=emb.extra.get("skipped_sites"),
               n_names_no_candidate=emb.extra.get("n_names_no_candidate"))  # fmt: skip
    if emb.status == "FAILED":
        out.update(detect_status=None, decode_status=None, decoded_ok=False, decoded_wrong=False,
                   bits_correct=0, covered=False, n_covered=0, changed=False)  # fmt: skip
        return out
    attack_seed = derive_seed(global_seed, attack, rec["sample_id"], k)
    attacked = ATTACKS[attack](emb.code, cfg, key, attack_seed, names)
    out["changed"] = attacked != emb.code
    det = detect(attacked, message, key, cfg, registry_sizes=(1,), method=method)
    n_covered = 0
    try:
        layout = build_layout(AstIndex.from_code(attacked), cfg, key)
        n_covered = len({v.index for v in read_votes(layout, key, cfg)})
    except (SyntaxError, ValueError):
        pass
    decoded = det.decoded_message
    out.update(
        detect_status=det.status,
        detect_reason=det.reason,
        score=det.score,
        n_votes=det.extra.get("n_votes"),
        decode_status=det.extra.get("decode_status"),
        n_erasures=det.extra.get("n_erasures"),
        bits_correct=int(det.extra.get("bits_correct") or 0),
        decoded_message=decoded,
        decoded_ok=decoded == expected,
        decoded_wrong=decoded is not None and decoded != expected,
        n_covered=n_covered,
        covered=n_covered == cfg.codeword_length,
        native_decision=det.native_decision,
    )
    return out


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Returns the Wilson interval (as ``bench.metrics.stats.wilson`` with alpha = 0.05).

    Args:
        successes: Cases whose message was recovered (or that meet the condition).
        n: Cases in the denominator.
        z: Quantile of the standard normal.
    """
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion(label: str, successes: int, n: int) -> str:
    """Returns the line of a proportion with its 95% Wilson interval.

    Args:
        label: Description of the proportion, printed before the numbers.
        successes: Cases whose message was recovered (or that meet the condition).
        n: Cases in the denominator.
    """
    if n == 0:
        return f"  {label}: 0/0 (n/a)"
    lo, hi = wilson(successes, n)
    return f"  {label}: {successes}/{n} = {successes / n:.4f} [Wilson 95%: {lo:.4f}, {hi:.4f}]"


def summarise(rows: list[dict[str, Any]], method: str, b: int) -> tuple[list[str], dict[str, Any]]:
    """Returns the summary lines of a profile and the numbers for criterion (a).

    Args:
        rows: Per-case records.
        method: Profile (``mcss`` or ``multimark``).
        b: Length of the codeword (B).
    """
    n = len(rows)
    statuses = Counter(r["embed_status"] for r in rows)
    reasons = Counter(r["embed_reason"] for r in rows if r["embed_status"] == "FAILED")
    big = [r for r in rows if (r["n_sites"] or 0) >= b]
    covered = [r for r in rows if r["covered"]]
    count = {
        "ok": sum(r["decoded_ok"] for r in rows),
        "wrong": sum(r["decoded_wrong"] for r in rows),
        "ambiguous": sum(r["decode_status"] == "ambiguous" for r in rows),
        "inconsistent": sum(r["decode_status"] == "inconsistent" for r in rows),
        "covered_ok": sum(r["decoded_ok"] for r in covered),
        "big_ambiguous": sum(r["decode_status"] == "ambiguous" for r in big),
        "big_wrong": sum(r["decoded_wrong"] for r in big),
    }
    bit_acc = sum(r["bits_correct"] for r in rows) / (MESSAGE_BITS * n) if n else math.nan
    files = len({r["sample_id"] for r in rows})
    lines = [
        f"method {method}: {n} cases ({files} files), B = {b}",
        "  embed status: "
        + ", ".join(f"{s} {statuses.get(s, 0)}" for s in ("OK", "PARTIAL", "FAILED"))
        + (f" (FAILED reasons: {dict(sorted(reasons.items()))})" if reasons else ""),
        f"  n_sites at embedding: mean {sum((r['n_sites'] or 0) for r in rows) / max(n, 1):.2f}; "
        f"N >= B: {len(big)}; skipped sites {sum((r['skipped_sites'] or 0) for r in rows)}; "
        f"names without candidate {sum((r['n_names_no_candidate'] or 0) for r in rows)}",
        proportion("message_accuracy (decoded == m, all cases)", count["ok"], n),
        f"  bit_accuracy (bits_correct / {MESSAGE_BITS}, mean): {bit_acc:.4f}",
        proportion("files with all B positions covered", len(covered), n),
        proportion("message_accuracy on covered files", count["covered_ok"], len(covered)),
        proportion("wrong decoded messages (all cases)", count["wrong"], n),
        proportion("wrong decoded messages (N >= B)", count["big_wrong"], len(big)),
        proportion("ambiguous decoding (all cases)", count["ambiguous"], n),
        proportion("ambiguous decoding (N >= B)", count["big_ambiguous"], len(big)),
        proportion("inconsistent decoding (all cases)", count["inconsistent"], n),
    ]
    count.update(n=n, n_covered=len(covered), n_big=len(big))
    return lines, count


def criterion(method: str, c: dict[str, Any]) -> str:
    """Returns the outcome of criterion (a) of P2 (without attacks only).

    Args:
        method: Profile (``mcss`` or ``multimark``).
        c: Numbers of :func:`summarise`.
    """
    if method == "mcss":
        ok = c["n"] > 0 and c["ok"] == c["n"]
        rule = "message_accuracy = 1.00 on all files"
    else:
        ok = c["n_covered"] > 0 and c["covered_ok"] == c["n_covered"] and c["wrong"] == 0
        rule = "message_accuracy = 1.00 on covered files and 0 wrong messages"
    return f"  criterion (a) of P2 ({rule}): {'PASS' if ok else 'FAIL'}"


RENAME_HIGH, RENAME_LOW, RENAME_ZERO = 0.95, 0.10, 0.02


def accuracy(rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Returns (recovered messages, cases).

    Args:
        rows: Per-case records.
    """
    return sum(bool(r["decoded_ok"]) for r in rows), len(rows)


def _rate(rows: Sequence[dict[str, Any]]) -> float:
    """Returns the fraction of recovered messages (NaN without cases).

    Args:
        rows: Per-case records.
    """
    ok, n = accuracy(rows)
    return ok / n if n else math.nan


def _cell(rows: Sequence[dict[str, Any]]) -> str:
    """Returns the cell of Table 5: rate and count, or ``n/a``.

    Args:
        rows: Per-case records.
    """
    ok, n = accuracy(rows)
    if not n:
        return "n/a"
    lo, hi = wilson(ok, n)
    return f"{ok}/{n} = {ok / n:.3f} [{lo:.3f}, {hi:.3f}]"


def rename_checks(rate: Callable[[str], float], suffix: str) -> list[tuple[str, bool, float]]:
    """Returns the expected orderings on the renamings (§4.4 point 3) for one reading.

    Every entry is (rule, outcome, gap from the limit, 0 if respected).

    Args:
        rate: Recovery rate of an attack on ``mcss``.
        suffix: ``""`` for the T1.4 names, ``"_lower"`` for the lowercase words.
    """
    r2, r4, r8, r16 = (rate(f"rename{r}{suffix}") for r in RENAME_R)
    rules = [
        (f"rename 2 >= {RENAME_HIGH:.2f}", r2 >= RENAME_HIGH, max(0.0, RENAME_HIGH - r2)),
        (f"rename 4 >= {RENAME_HIGH:.2f}", r4 >= RENAME_HIGH, max(0.0, RENAME_HIGH - r4)),
        (f"rename 8 < {RENAME_LOW:.2f}", r8 < RENAME_LOW, max(0.0, r8 - RENAME_LOW)),
        (f"rename 16 ~ 0 (<= {RENAME_ZERO:.2f})", r16 <= RENAME_ZERO, max(0.0, r16 - RENAME_ZERO)),
        ("rename 2 >= 4 >= 8 >= 16", r2 >= r4 >= r8 >= r16, 0.0),
    ]
    return [(name, bool(ok) and not math.isnan(gap), gap) for name, ok, gap in rules]


def table5_lines(rows: list[dict[str, Any]], methods: Sequence[str]) -> list[str]:
    """Returns Table 5 per profile, the two readings of the renaming side by side and the orderings.

    The expected orderings are checked only for ``mcss``: they are those of the paper.

    Args:
        rows: Per-case records.
        methods: Profiles of the report.
    """
    by: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["method"], r["attack"]), []).append(r)
    lines = ["## MCSS Table 5 (message_accuracy = open decoding equal to the message; Wilson 95%)"]
    for method in methods:
        lines += ["", f"### {method}",
                  f"  {'attack':<24}{'recovered':<34}{'changed':>9}{'bit_acc':>9}"]  # fmt: skip
        for attack in TABLE5:
            mine = by.get((method, attack), [])
            if not mine:
                continue
            changed = sum(bool(r.get("changed")) for r in mine) / len(mine)
            bits = sum(r["bits_correct"] for r in mine) / (MESSAGE_BITS * len(mine))
            lines.append(f"  {attack:<24}{_cell(mine):<34}{changed:>9.3f}{bits:>9.3f}")
        lines += ["", f"  rename r, the two readings side by side ({method}):",
                  f"  {'r':<6}{'T1.4 pool names (main)':<36}"
                  f"{'random lowercase word':<36}"]  # fmt: skip
        for r in RENAME_R:
            pool = by.get((method, f"rename{r}"), [])
            low = by.get((method, f"rename{r}_lower"), [])
            lines.append(f"  {r:<6}{_cell(pool):<36}{_cell(low):<36}")
    if "mcss" not in methods:
        return lines

    def rate(attack: str) -> float:
        """Returns the recovery rate of an attack on ``mcss``."""
        return _rate(by.get(("mcss", attack), []))

    lines += ["", "## expected orderings of Table 5 on mcss (PIPELINE §4.4 point 3; orderings, "
              "not exact values)"]  # fmt: skip
    none = rate("none")
    lines.append(f"  no attack = 1.00: {'PASS' if none == 1.0 else 'FAIL'} ({none:.3f})")
    channels = {c: rate(f"invert_{c}") for c in MCSS_CHANNELS}
    known = {c: v for c, v in channels.items() if not math.isnan(v)}
    worst = min(known.values()) if known else math.nan
    best = max(known.values()) if known else math.nan
    order = ", ".join(f"{c} {v:.3f}" for c, v in sorted(known.items(), key=lambda x: x[1]))
    lines.append(f"  channel inversions, worst to best: {order}")
    worst_ok = channels["operand_order"] == worst
    best_ok = channels["none_check"] == best
    lines.append(f"  operand_order is the worst (ties allowed): {'PASS' if worst_ok else 'FAIL'}")
    lines.append(f"  none_check is the best (ties allowed): {'PASS' if best_ok else 'FAIL'}")
    score: dict[str, tuple[int, float]] = {}
    for label, suffix in (("T1.4 pool names (main)", ""), ("random lowercase word", "_lower")):
        checks = rename_checks(rate, suffix)
        lines.append(f"  rename, {label}:")
        for name, ok, gap in checks:
            extra = f" (off by {gap:.3f})" if not ok and gap > 0 else ""
            lines.append(f"    {name}: {'PASS' if ok else 'FAIL'}{extra}")
        score[label] = (sum(ok for _, ok, _ in checks), sum(g for _, _, g in checks))
    (a, (pa, ga)), (b, (pb, gb)) = score.items()
    if (pa, -ga) == (pb, -gb):
        verdict = "the two readings are equally close to the paper"
    else:
        closer = a if (pa, -ga) > (pb, -gb) else b
        verdict = f"closer to the pattern of the paper: {closer}"
    lines.append(
        f"  -> {verdict} (rename checks passed: {a} {pa}/5, {b} {pb}/5; total distance "
        f"from the limits {ga:.3f} and {gb:.3f})"
    )
    return lines


def read_selection(path: Path) -> list[dict[str, Any]]:
    """Returns the rows of the selection.

    Args:
        path: JSONL of the selection (``--selection``).

    Raises:
        AttackError: If a row lacks ``sample_id`` or ``code``, the file is empty or has duplicates.
    """
    rows = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if line.strip():
                rec = json.loads(line)
                if "sample_id" not in rec or "code" not in rec:
                    raise AttackError(f"{path}:{i}: sample_id and code are required")
                rows.append(rec)
    if not rows:
        raise AttackError(f"{path} is empty")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise AttackError(f"{path}: duplicate sample_id")
    return rows


def sha256(path: Path) -> str:
    """Returns the SHA-256 of a file.

    Args:
        path: Input file written in the header.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, text: str) -> None:
    """Writes atomically a file that must not exist.

    Args:
        path: Report or records file.
        text: Content to write.

    Raises:
        AttackError: If the file already exists.
    """
    if path.exists():
        raise AttackError(f"{path} already exists: choose a new name (logs are never overwritten)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def native_fields(cfg: Any) -> dict[str, Any]:
    """Returns the fields of a library configuration, by name.

    Args:
        cfg: ``multimark.config.Config`` of a profile.
    """
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}


EXISTS = "already exists: choose a new name (logs are never overwritten)"
PAIRS = ((True, True), (True, False), (False, True), (False, False))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Returns the parsed command-line arguments.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--selection", required=True, type=Path, help="mcss_selftest_eel_<c>.jsonl")
    p.add_argument(
        "--attack",
        choices=[*sorted(ATTACKS), "table5"],
        default="none",
        help="one attack, or table5 = all the attacks of MCSS Table 5",
    )
    p.add_argument(
        "--names-pool",
        type=Path,
        help="data/attack_pools/python.json (names of T1.4, for rename<r>)",
    )
    p.add_argument("--keys", type=int, default=1, help="keys (and messages) per file")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--report", required=True, type=Path, help="text report (must not exist)")
    p.add_argument("--records", type=Path, help="per-case JSONL (optional, must not exist)")
    p.add_argument("--library", type=Path, default=DEFAULT_LIBRARY, help="multimark copy")
    p.add_argument("--global-seed", type=int, default=GLOBAL_SEED)
    p.add_argument("--workers", type=int, default=1)
    return p.parse_args(argv)


def execute(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    """Runs checks and cases, and returns the records and the header of the summary.

    Args:
        args: Command-line arguments.

    Raises:
        AttackError: If an output already exists, the library is not aligned or the selection is
            invalid.
    """
    for out in (args.report, args.records):
        if out is not None and out.exists():
            raise AttackError(f"{out} {EXISTS}")
    if args.keys < 1:
        raise AttackError("--keys must be >= 1")
    multimark = import_library(args.library)
    commit, link = library_commit(args.library), submodule_commit()
    if link is not None and commit != link:
        raise AttackError(
            f"library at {commit} but submodule at {link}: "
            "run bash scripts/apply_patches.sh multimark"
        )
    selection = read_selection(args.selection)
    attacks = TABLE5 if args.attack == "table5" else (args.attack,)
    names: tuple[str, ...] = ()
    if any(a in NEEDS_NAMES for a in attacks):
        if args.names_pool is None or not args.names_pool.is_file():
            raise AttackError("rename<r> needs --names-pool data/attack_pools/python.json")
        names = tuple(sorted(json.loads(args.names_pool.read_text(encoding="utf-8"))["names"]))
        if not names:
            raise AttackError(f"{args.names_pool}: empty name pool")
    tasks = [(str(args.library), {**rec, "_method": m}, k, a, args.global_seed, names)
             for a in attacks for m in args.methods for rec in selection
             for k in range(args.keys)]  # fmt: skip
    t0 = time.perf_counter()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            rows = pool.map(run_case, tasks, chunksize=8)
    else:
        rows = [run_case(t) for t in tasks]
    elapsed = time.perf_counter() - t0
    header = [
        f"mcss_paper_attacks.py: attack = {args.attack} (MCSS Table 5, PIPELINE_metodo.md §4.4 "
        "point 3; criterion (a) of P2 with attack none)",
        f"selection: {args.selection} ({len(selection)} files, sha256 {sha256(args.selection)})",
        f"library: {args.library} at {commit} (multimark {multimark.__version__}); "
        f"submodule {link}",
        f"global_seed {args.global_seed}; keys per file {args.keys}; seeds "
        f"derive_seed(global_seed, '{MSG_LABEL}' | '{KEY_LABEL}', sample_id, k)",
        f"python {platform.python_version()}; workers {args.workers}; elapsed {elapsed:.1f} s",
        *(
            [
                f"names pool: {args.names_pool} ({len(names)} names, sha256 "
                f"{sha256(args.names_pool)})"
            ]
            if names
            else []
        ),  # fmt: skip
        "message_accuracy = open decoding equal to the message (failed embeddings count as not "
        "recovered); covered = every codeword position has at least one vote after the attack; "
        "intervals: Wilson 95%",
        "",
    ]
    return rows, header


def report_lines(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[str]:
    """Returns the summary per profile, criterion (a) without attacks and the paired outcome.

    With ``--attack table5`` it returns Table 5 and its orderings.

    Args:
        args: Command-line arguments.
        rows: Per-case records.
    """
    cfgs = profiles()
    if args.attack == "table5":
        head = [f"profile {m}: {json.dumps(native_fields(cfgs[m]), sort_keys=True)}"
                for m in args.methods]  # fmt: skip
        return [*head, "", *table5_lines(rows, args.methods)]
    lines: list[str] = []
    for method in args.methods:
        cfg = cfgs[method]
        lines.append(f"profile {method}: {json.dumps(native_fields(cfg), sort_keys=True)}")
        mine = [r for r in rows if r["method"] == method]
        body, count = summarise(mine, method, cfg.codeword_length)
        lines += body
        if args.attack == "none":
            lines.append(criterion(method, count))
        lines.append("")
    if set(args.methods) == set(METHODS):
        pairs: dict[str, dict[str, bool]] = {}
        for r in rows:
            case = f"{r['sample_id']}#{r['key_index']}"
            pairs.setdefault(case, {})[r["method"]] = r["decoded_ok"]
        both = Counter((v["mcss"], v["multimark"]) for v in pairs.values())
        outcome = ", ".join(f"{k}: {both.get(k, 0)}" for k in PAIRS)
        lines.append(f"paired outcome (mcss ok, multimark ok): {outcome}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the cases and writes the report; returns 0, or 1 on an ``AttackError``.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    args = parse_args(argv)
    try:
        rows, header = execute(args)
        text = "\n".join(header + report_lines(args, rows)).rstrip("\n") + "\n"
        write_new(args.report, text)
        if args.records is not None:
            write_new(args.records, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    except AttackError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(f"[OK] {len(rows)} cases -> {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
