"""Inventory of the multimark sites on the samples of the benchmark (``PIPELINE_metodo.md``, P0).

``PIPELINE_metodo.md`` is the specification of the MultiMark library, PIPELINE for short, and P0 one
of its phases; MD numbers are the deviations from the MCSS paper listed in ``docs/audit/mcss.md``.

It runs in the **posthoc** environment (Python >= 3.9, standard library only plus the ``multimark``
package). The package is imported from ``build/patched/multimark`` (copy of the submodule made by
``scripts/apply_patches.sh multimark``), as in the workers; the script stops if ``multimark`` comes
from another folder. No computation is reimplemented here: for every sample
``multimark.inventory.inventory_code``, for every group ``multimark.inventory.summarize`` and
``format_summary``.

Inputs: the JSONL files of ``scripts/export_inventory_inputs.py`` (bench-core), one file per group,
with the fields ``sample_id``, ``code``, ``dataset``, ``problem_key``, ``language``, ``source``,
``model_id``, ``sample_index``, ``split``, ``loc``.

Outputs, in ``--out-dir``:

- ``<group>.<variant>.csv``: per sample, the fields of the input (without ``code``; ``loc`` renamed
  ``loc_bench``) followed by the columns of ``inventory_code`` (``parse_ok``, ``error``,
  ``n_sites_total``, ``n_sites_<channel>``, ``n_vars``, ``n_functions``, ``loc``, ...);
- ``--summary`` (text, usually ``<out-dir>/summary.<variant>.txt``) and ``--summary-json``: summary
  of every group, then per dataset (if the group has more than one), per band of ``loc_bench``
  (``LOC_BANDS``: 1–5, 6–10, 11–20, 21–40, 41+) and per band of ``n_sites_total`` (``SITE_BANDS``,
  as PIPELINE §5.6: 1–7, 8–12, 13–19, 20–31, 32–55, 56+). The samples outside every band (0 lines, 0
  sites) are counted apart.

``<variant>`` sums up the options (``canonical-kind_guards-on_params-off`` for the multimark base;
with ``--module-level on`` ``_modlevel-on`` is added, with ``--single-letter`` other than
``exclude`` ``_singleletter-<value>`` is added, point 9 of PIPELINE v1.2.6 §4.2; with ``--linking``
other than ``function_channel`` ``_linking-<value>`` is added, with ``--name-variant`` other than
``V2`` ``_names-<value>`` is added: they are the conditions of the reader that depend on the linking
and on the names variant, MD20 and MD23 of the library, to count the ``mcss`` sites with the rules
of the pipeline v1.3.0). ``--channels`` (``mcss8``: channels 1-8 of MCSS; ``extended``: channels
1-14 of the multimark base) is required, because the default of the library changed in P1 (14
channels): it does not enter the name of the variant but the summary, and
``scripts/inventory_sites.sh`` separates the outputs by submodule commit. As in the other phases, an
output file that already exists with the same content is not rewritten; with a different content the
script stops without touching it.

Usage (see scripts/inventory_sites.sh, which runs export and inventory in one job)::

    <posthoc>/bin/python scripts/inventory_sites.py --input DIR_OR_FILE [...] --out-dir DIR \\
        --channels extended --summary DIR/summary.canonical-kind_guards-on_params-off.txt \\
        [--include-params] [--module-level on]

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    DEFAULT_LIBRARY: Patched copy of the MultiMark library imported by default.
    INPUT_FIELDS: Input fields copied into the table.
    LOC_FIELD: Name of the column with the lines of code of the benchmark (input ``loc``).
    OPTIONAL_FIELDS: Optional input fields, copied into the table and summarized apart if present
        (``role`` of the CodeNet pool): the groups without them give the same outputs as before.
    LOC_BANDS: Closed ``[low, high]`` bands of ``loc_bench`` (decision of the user of 13 November
        2026); ``None`` = no limit.
    SITE_BANDS: Site bands of PIPELINE §5.6 (bounds 13, 20, 32 of the table of §3.10.3).
    CHANNEL_SETS: Allowed values of ``--channels``.
    SINGLE_LETTER_MODES: Values of ``names.single_letter`` (multimark ``names.SINGLE_LETTER_MODES``,
        point 9 of PIPELINE v1.2.6 §4.2); ``exclude`` is the library default and does not enter the
        variant name.
    LINKING_MODES: Bit linking modes (multimark ``linking.LINKING_MODES``, library 4ea0d43, MD20);
        needed only by the conditions of the reader that depend on them.
    NAME_VARIANTS: Names variants (multimark ``names.NAME_VARIANTS``, library 4ea0d43, MD23).
    DEFAULT_LINKING: Library default of the linking; it does not enter the variant name.
    DEFAULT_NAME_VARIANT: Library default of the names variant; it does not enter the variant name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIBRARY = REPO_ROOT / "build" / "patched" / "multimark"
INPUT_FIELDS = (
    "sample_id",
    "dataset",
    "problem_key",
    "language",
    "source",
    "model_id",
    "sample_index",
    "split",
)
LOC_FIELD = "loc_bench"
OPTIONAL_FIELDS = ("role",)
LOC_BANDS: tuple[tuple[int, int | None], ...] = ((1, 5), (6, 10), (11, 20), (21, 40), (41, None))
SITE_BANDS: tuple[tuple[int, int | None], ...] = (
    (1, 7),
    (8, 12),
    (13, 19),
    (20, 31),
    (32, 55),
    (56, None),
)


class InventoryError(RuntimeError):
    """Invalid input, or output already present with a different content."""


def import_library(library: Path) -> Any:
    """Imports ``multimark.inventory`` from ``library`` (before any other path).

    Args:
        library: Folder of the patched copy of the library.

    Raises:
        InventoryError: If the folder is missing or the imported package comes from elsewhere.
    """
    library = library.resolve()
    if not (library / "multimark" / "__init__.py").is_file():
        raise InventoryError(
            f"{library}/multimark not found: run bash scripts/apply_patches.sh multimark"
        )
    sys.path.insert(0, str(library))
    import multimark
    from multimark import inventory

    origin = Path(multimark.__file__).resolve().parent
    if origin != library / "multimark":
        raise InventoryError(f"multimark imported from {origin}, expected {library / 'multimark'}")
    return inventory


def source_commit(library: Path) -> str:
    """Returns the commit of the copied submodule (``build/patched/multimark.source_commit``).

    Args:
        library: Folder of the patched copy of the library.
    """
    path = library.with_name(library.name + ".source_commit")
    return path.read_text(encoding="utf-8").strip() if path.is_file() else "unknown"


CHANNEL_SETS = ("mcss8", "extended")
SINGLE_LETTER_MODES = ("exclude", "extend_except_loop", "extend_all")
LINKING_MODES = ("function_channel", "function_single_run", "positional")
NAME_VARIANTS = ("V0", "V1", "V1b", "V2", "V2b")
DEFAULT_LINKING, DEFAULT_NAME_VARIANT = "function_channel", "V2"


def variant_name(
    canonical: str,
    guards: bool,
    include_params: bool,
    module_level: bool = False,
    single_letter: str = "exclude",
    linking: str = DEFAULT_LINKING,
    name_variant: str = DEFAULT_NAME_VARIANT,
    bits_per_name: int = 1,
    same_kind: str = "off",
    natural_forms: str = "off",
) -> str:
    """Returns the variant name of the inventory options.

    The suffixes ``_modlevel-on``, ``_singleletter-<value>``, ``_linking-<value>``,
    ``_names-<value>``, ``_bpn-<value>``, ``_samekind-<value>`` and ``_natural-<value>`` appear only
    if they differ from the default: with the defaults the names stay those of P0/P1.

    Args:
        canonical: Canonical form mode (``kind`` for the multimark base).
        guards: Whether the guards are on.
        include_params: Whether the function parameters count as variables.
        module_level: Whether module-level code is read.
        single_letter: Value of ``names.single_letter``.
        linking: Bit linking mode.
        name_variant: Names variant of the reader (``V0`` … ``V2b``).
        bits_per_name: Bits carried by one name.
        same_kind: Value of ``canonical.same_kind``.
        natural_forms: Value of the natural forms option (MD29).
    """
    return (
        f"canonical-{canonical}_guards-{'on' if guards else 'off'}"
        f"_params-{'on' if include_params else 'off'}"
        + ("_modlevel-on" if module_level else "")
        + ("" if single_letter == "exclude" else f"_singleletter-{single_letter}")
        + ("" if linking == DEFAULT_LINKING else f"_linking-{linking}")
        + ("" if name_variant == DEFAULT_NAME_VARIANT else f"_names-{name_variant}")
        + ("" if bits_per_name == 1 else f"_bpn-{bits_per_name}")
        + ("" if same_kind == "off" else f"_samekind-{same_kind}")
        + ("" if natural_forms == "off" else f"_natural-{natural_forms}")
    )


def input_files(paths: Sequence[Path]) -> list[Path]:
    """Returns the JSONL files from files or folders (``*.jsonl`` in name order).

    Args:
        paths: Files or folders given with ``--input``.

    Raises:
        InventoryError: If a path does not exist or no JSONL is found.
    """
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(path.glob("*.jsonl")))
        elif path.is_file():
            out.append(path)
        else:
            raise InventoryError(f"input not found: {path}")
    if not out:
        raise InventoryError("no JSONL input")
    return out


def read_records(path: Path) -> list[dict[str, Any]]:
    """Returns the rows of the JSONL; every row must have ``code`` (a string) and the export fields.

    Args:
        path: JSONL of one group.

    Raises:
        InventoryError: If a row lacks fields.
    """
    records = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            missing = [k for k in (*INPUT_FIELDS, "code", "loc") if k not in obj]
            if missing or not isinstance(obj.get("code"), str):
                raise InventoryError(f"{path}:{lineno}: missing fields {missing or ['code']}")
            records.append(obj)
    return records


def inventory_rows(
    inventory: Any, records: Sequence[dict[str, Any]], options: dict[str, Any]
) -> list[dict[str, Any]]:
    """Returns the rows per sample: input fields plus the library's ``inventory_code``.

    Args:
        inventory: Module ``multimark.inventory``.
        records: Rows of the JSONL of a group.
        options: Keyword arguments of ``inventory_code``.
    """
    rows = []
    for rec in records:
        row: dict[str, Any] = {k: rec[k] for k in INPUT_FIELDS}
        row.update({k: rec[k] for k in OPTIONAL_FIELDS if k in rec})
        row[LOC_FIELD] = rec["loc"]
        row.update(inventory.inventory_code(rec["code"], **options))
        rows.append(row)
    return rows


def in_band(value: int, band: tuple[int, int | None]) -> bool:
    """Tells whether ``value`` is in the closed band ``[low, high]`` (``high = None``: no limit).

    Args:
        value: Lines of code or number of sites.
        band: ``(low, high)`` of the band.
    """
    low, high = band
    return value >= low and (high is None or value <= high)


def band_label(field: str, band: tuple[int, int | None]) -> str:
    """Returns the label of a band, ``<field> <low>-<high>`` or ``<field> <low>+``.

    Args:
        field: Column of the band.
        band: ``(low, high)`` of the band.
    """
    low, high = band
    return f"{field} {low}+" if high is None else f"{field} {low}-{high}"


def strata(rows: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Returns the subsets summarized besides the whole group.

    Per dataset (if more than one), per band of ``loc_bench`` (``LOC_BANDS``) and per band of
    ``n_sites_total`` (``SITE_BANDS``, analysed samples only). Closed bands, decided by the user on
    13 November 2026.

    Args:
        rows: Inventory rows of a group, one per sample.
    """
    out: list[tuple[str, list[dict[str, Any]]]] = []
    datasets = sorted({str(r["dataset"]) for r in rows})
    if len(datasets) > 1:
        out.extend((f"dataset={d}", [r for r in rows if r["dataset"] == d]) for d in datasets)
    for field in OPTIONAL_FIELDS:
        values = sorted({str(r[field]) for r in rows if field in r})
        out.extend((f"{field}={v}", [r for r in rows if str(r.get(field)) == v]) for v in values)
    for band in LOC_BANDS:
        out.append((band_label("loc", band), [r for r in rows if in_band(r[LOC_FIELD], band)]))
    parsed = [r for r in rows if r.get("parse_ok")]
    for band in SITE_BANDS:
        sel = [r for r in parsed if in_band(r["n_sites_total"], band)]
        out.append((band_label("n_sites_total", band), sel))
    return out


def outside_bands(rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Returns the counts of samples with ``loc_bench`` = 0 and with ``n_sites_total`` = 0.

    The second count is over the analysed samples only. These samples are outside every band.

    They enter no band, but are counted in the summary (no sample disappears silently); the samples
    that cannot be analysed are already in the ``parse_errors`` count.

    Args:
        rows: Inventory rows of a group, one per sample.
    """
    loc_out = sum(1 for r in rows if not any(in_band(r[LOC_FIELD], b) for b in LOC_BANDS))
    parsed = [r for r in rows if r.get("parse_ok")]
    sites_out = sum(
        1 for r in parsed if not any(in_band(r["n_sites_total"], b) for b in SITE_BANDS)
    )
    return loc_out, sites_out


def csv_bytes(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> bytes:
    """Returns the CSV of the rows, with the given columns and ``\\n`` line endings.

    Args:
        rows: Inventory rows of a group, one per sample.
        columns: Columns of the CSV, in order.
    """
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def write_if_new(path: Path, data: bytes) -> str:
    """Writes atomically; returns ``"unchanged"`` if the same content is already there.

    Args:
        path: CSV, summary or JSON summary to write.
        data: Bytes to write.

    Returns:
        ``"written"`` or ``"unchanged"``.

    Raises:
        InventoryError: If the file exists with a different content (it is not overwritten).
    """
    if path.exists():
        if hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(data).digest():
            return "unchanged"
        raise InventoryError(f"{path} exists with different content: move it away and rerun")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # one name per process
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return "written"


def build_parser() -> argparse.ArgumentParser:
    """Returns the parser of the command-line arguments."""
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--input", nargs="+", required=True, type=Path, help="JSONL files or dirs")
    p.add_argument("--out-dir", required=True, type=Path, help="per-sample tables")
    p.add_argument("--summary", type=Path, help="text summary (default: stdout)")
    p.add_argument("--summary-json", type=Path, help="summary as JSON")
    p.add_argument("--library", type=Path, default=DEFAULT_LIBRARY, help="patched multimark copy")
    p.add_argument("--canonical", default="kind", help="canonical forms: kind (base) or paper")
    p.add_argument("--no-guards", action="store_true", help="drop semantic channel conditions")
    p.add_argument("--include-params", action="store_true", help="count parameters as names")
    p.add_argument(
        "--module-level",
        choices=("on", "off"),
        default="off",
        help="module-level variables as name sites (names.module_level)",
    )
    p.add_argument(
        "--channels",
        choices=CHANNEL_SETS,
        required=True,
        help="structural channels: mcss8 (1-8, mcss) or extended (1-14, multimark base)",
    )
    p.add_argument(
        "--single-letter",
        choices=SINGLE_LETTER_MODES,
        default="exclude",
        help="one-letter variables as name sites (names.single_letter, default: exclude)",
    )
    p.add_argument(
        "--linking",
        choices=LINKING_MODES,
        default=DEFAULT_LINKING,
        help="bit linking, for the reader conditions that depend on it (mcss: positional)",
    )
    p.add_argument(
        "--name-variant",
        choices=NAME_VARIANTS,
        default=DEFAULT_NAME_VARIANT,
        help="names channel variant, for the reader conditions that depend on it (mcss: V1)",
    )
    # [multimark v1.3.2/v1.3.9] options of the P2 rounds: the library accepts them from a4c9f7f
    # (bits_per_name, same_kind) and from the commit of MD29 (natural_forms)
    p.add_argument(
        "--bits-per-name",
        type=int,
        choices=(1, 2),
        default=1,
        help="names.bits_per_name: n_sites_total counts each name this many times (default: 1)",
    )
    p.add_argument(
        "--same-kind",
        choices=("off", "binding_order"),
        default="off",
        help="canonical.same_kind: comparisons between two names (default: off)",
    )
    p.add_argument(
        "--natural-forms",
        choices=("off", "const_left", "const_left_zero"),
        default="off",
        help="canonical.natural_forms: no site with a constant operand (default: off)",
    )
    return p


def library_options(args: argparse.Namespace) -> dict[str, Any]:
    """Returns the arguments of ``inventory_code``, the optional ones only if not the default.

    Args:
        args: Command-line arguments.
    """
    options = {
        "canonical": args.canonical,
        "guards": not args.no_guards,
        "include_params": args.include_params,
        "module_level": args.module_level == "on",
        "channels": args.channels,
    }
    # Only if it differs from the default: with ``exclude`` summaries and calls stay as before
    # (same outputs, also with a library without the option).
    if args.single_letter != "exclude":
        options["single_letter"] = args.single_letter
    # As above: only if they differ from the default (the library accepts them from 4ea0d43).
    if args.linking != DEFAULT_LINKING:
        options["linking"] = args.linking
    if args.name_variant != DEFAULT_NAME_VARIANT:
        options["name_variant"] = args.name_variant
    # As above: only if they differ from the default (summaries and calls as before).
    if args.bits_per_name != 1:
        options["bits_per_name"] = args.bits_per_name
    if args.same_kind != "off":
        options["same_kind"] = args.same_kind
    if args.natural_forms != "off":
        options["natural_forms"] = args.natural_forms
    return options


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the tables and the summaries; returns 0, or 1 on an ``InventoryError``.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    args = build_parser().parse_args(argv)
    try:
        inventory = import_library(args.library)
        options = library_options(args)
        variant = variant_name(
            args.canonical,
            not args.no_guards,
            args.include_params,
            args.module_level == "on",
            args.single_letter,
            args.linking,
            args.name_variant,
            args.bits_per_name,
            args.same_kind,
            args.natural_forms,
        )
        columns = [*INPUT_FIELDS, LOC_FIELD, "parse_ok", "error", *inventory.STAT_COLUMNS]
        commit = source_commit(args.library.resolve())
        text = [
            f"multimark source commit: {commit}",
            f"options: {variant}, channels={args.channels}"
            + ("" if args.single_letter == "exclude" else f", single_letter={args.single_letter}")
            + ("" if args.linking == DEFAULT_LINKING else f", linking={args.linking}")
            + (
                ""
                if args.name_variant == DEFAULT_NAME_VARIANT
                else f", name_variant={args.name_variant}"
            )
            + ("" if args.bits_per_name == 1 else f", bits_per_name={args.bits_per_name}")
            + ("" if args.same_kind == "off" else f", same_kind={args.same_kind}")
            + ("" if args.natural_forms == "off" else f", natural_forms={args.natural_forms}"),
            "loc bands: " + ", ".join(band_label("loc", b) for b in LOC_BANDS),
            "site bands: " + ", ".join(band_label("n_sites_total", b) for b in SITE_BANDS),
            "",
        ]
        summary_json: dict[str, Any] = {"source_commit": commit, "options": options, "groups": {}}
        for path in input_files(args.input):
            records = read_records(path)
            rows = inventory_rows(inventory, records, options)
            out = args.out_dir / f"{path.stem}.{variant}.csv"
            extra = [f for f in OPTIONAL_FIELDS if any(f in r for r in rows)]
            head = [*INPUT_FIELDS, *extra]
            outcome = write_if_new(out, csv_bytes(rows, [*head, *columns[len(INPUT_FIELDS) :]]))
            print(
                f"[{'SKIP' if outcome == 'unchanged' else 'OK'}] {path.stem}: "
                f"{len(rows)} rows -> {out}",
                file=sys.stderr,
                flush=True,
            )
            input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            loc_mismatch = sum(1 for r in rows if r.get("parse_ok") and r["loc"] != r[LOC_FIELD])
            loc_out, sites_out = outside_bands(rows)
            group: dict[str, Any] = {
                "input_sha256": input_sha,
                "loc_mismatch": loc_mismatch,
                "outside_loc_bands": loc_out,
                "outside_site_bands": sites_out,
                "summary": inventory.summarize(rows),
                "strata": {},
            }
            text.append(inventory.format_summary(group["summary"], path.stem))
            text.append(f"input sha256: {input_sha}")
            text.append(f"rows with library loc != bench loc: {loc_mismatch}")
            text.append(f"rows outside loc bands (loc_bench = 0): {loc_out}")
            text.append(f"parsed rows outside site bands (n_sites_total = 0): {sites_out}")
            text.append("")
            for label, sel in strata(rows):
                summary = inventory.summarize(sel)
                group["strata"][label] = summary
                text.append(inventory.format_summary(summary, f"{path.stem} [{label}]"))
            summary_json["groups"][path.stem] = group
        report = "\n".join(text).rstrip("\n") + "\n"
        if args.summary:
            write_if_new(args.summary, report.encode("utf-8"))
        else:
            sys.stdout.write(report)
        if args.summary_json:
            data = json.dumps(summary_json, indent=2, sort_keys=True) + "\n"
            write_if_new(args.summary_json, data.encode("utf-8"))
    except InventoryError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
